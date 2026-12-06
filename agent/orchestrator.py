import json
import os
from typing import List
from openai import OpenAI
from agent.tools import CALCULATOR_TOOL_SCHEMA, safe_calculate
from agent.verifier import EvidenceVerifier
from retrieval.hybrid_retriever import HybridRetriever
from schemas import AgentState, RetrievalResult, VerifiedReport


class ESGAgentOrchestrator:
    """
    纯 Python 显式状态机（去黑盒框架依赖）：
    - Router: 自动分流 FastPath（单点提取）与 DeepMode（多跳/计算核验）
    - Tool Calling: 强制调用 AST 安全计算沙箱，禁止大模型心算
    - Verifier: 后置证据页码强校验与低置信度安全拒答
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        client: OpenAI,
        model: str = "deepseek-chat",
        max_steps: int = 5,
    ):
        self.retriever = retriever
        self.client = client
        self.model = model
        self.max_steps = max_steps
        self.verifier = EvidenceVerifier()

    def _route_query(self, question: str) -> str:
        """轻量级复杂度路由：判断是否涉及跨年对比、比例/同比计算或多指标核验"""
        deep_keywords = [
            "同比", "环比", "增长率", "下降", "变化率", "占比", "比例",
            "总和", "合计", "对比", "趋势", "计算", "平均", "减排率", "多跳",
        ]
        if any(kw in question for kw in deep_keywords):
            return "DeepMode"
        return "FastPath"

    def _format_context(self, results: List[RetrievalResult]) -> str:
        blocks = []
        for idx, r in enumerate(results, start=1):
            pages_str = ",".join(map(str, r.chunk.pages))
            blocks.append(
                f"[片段 {idx} | 类型: {r.chunk.chunk_type} | 页码: {pages_str} | 章节: {r.chunk.section}]\n"
                f"{r.chunk.content}"
            )
        return "\n\n---\n\n".join(blocks)

    def run(self, question: str, verbose: bool = True) -> AgentState:
        route = self._route_query(question)
        state = AgentState(question=question, route=route, max_steps=self.max_steps)

        if verbose:
            print(f"\n[Router] 问题: {question} -> 路由决策: {route}")

        # 1. 混合检索取证
        top_k = 4 if route == "FastPath" else 8
        state.retrieved_results = self.retriever.retrieve(question, top_k=top_k)
        hit_pages = sorted({p for r in state.retrieved_results for p in r.chunk.pages})
        if verbose:
            print(f"[Retrieval] 命中 {len(state.retrieved_results)} 条片段，覆盖页码: {hit_pages}")

        context_str = self._format_context(state.retrieved_results)

        system_prompt = (
            "你是一名严谨的制造业 ESG 报告研判审计专家。\n"
            "【严格约束】\n"
            "1. 只能依据提供的【检索证据】作答，严禁编造任何未披露的数据。\n"
            "2. 若涉及任何数值计算（同比、占比、求和、差值等），必须调用 `safe_calculate` 工具，严禁心算！\n"
            "3. 最终回答必须严格输出 JSON，字段包含：\n"
            '   {"answer": str, "numeric_value": float|null, "unit": str|null, '
            '"citations": [{"page": int, "quote": str}], "confidence": float(0-1), '
            '"status": "SUPPORTED" | "INSUFFICIENT_EVIDENCE"}\n'
            "4. `citations.quote` 必须是检索证据中的连续原文片段，用于后置程序自动核验。\n"
            "5. 若原文未披露相关指标，必须将 `status` 设为 `INSUFFICIENT_EVIDENCE`。"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"【检索证据】\n{context_str}\n\n【研判问题】\n{question}",
            },
        ]

        # 2. 状态机主循环（FastPath 最多 1 步，DeepMode 支持多步 Tool Calling）
        max_loop = 1 if route == "FastPath" else state.max_steps
        tools = [CALCULATOR_TOOL_SCHEMA] if route == "DeepMode" else None

        raw_json_str = ""
        for step in range(1, max_loop + 1):
            state.step = step
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            resp = self.client.chat.completions.create(**kwargs)
            if resp.usage:
                state.input_tokens += resp.usage.prompt_tokens
                state.output_tokens += resp.usage.completion_tokens

            msg = resp.choices[0].message

            # 若触发 Tool Calling，执行安全沙箱并回填结果
            if msg.tool_calls:
                messages.append(msg.model_dump())
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments)
                    calc_res = safe_calculate(args.get("expression", ""))
                    state.tool_traces.append(
                        {"step": step, "tool": tc.function.name, "args": args, "output": calc_res}
                    )
                    if verbose:
                        print(f"[Step {step} | Tool] {tc.function.name}({args}) -> {calc_res}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(calc_res, ensure_ascii=False),
                        }
                    )
                continue

            raw_json_str = msg.content or ""
            break

        # 3. 解析结构化 JSON 并执行后置证据强校验
        try:
            cleaned = raw_json_str.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            data = json.loads(cleaned)
            report = VerifiedReport(route_used=route, **data)
        except Exception as e:
            report = VerifiedReport(
                answer=f"模型输出解析失败，触发安全降级: {e}",
                citations=[],
                confidence=0.0,
                status="INSUFFICIENT_EVIDENCE",
                route_used=route,
            )

        state.final_report = self.verifier.verify(report, state.retrieved_results)
        if verbose:
            print(
                f"[Verifier] 最终状态: {state.final_report.status} | "
                f"置信度: {state.final_report.confidence:.2f} | "
                f"备注: {state.final_report.verification_note}"
            )
        return state