import argparse
import json
import os
import time
from typing import Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from agent.orchestrator import ESGAgentOrchestrator
from parser.pdf_parser import ESGDocumentParser
from retrieval.hybrid_retriever import HybridRetriever


def load_dataset(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def is_numeric_close(pred, gold, tol: float = 0.02) -> bool:
    if pred is None or gold is None:
        return False
    if gold == 0:
        return abs(pred) < 1e-4
    return abs(pred - gold) / abs(gold) <= tol


def evaluate_ours(orchestrator: ESGAgentOrchestrator, dataset: List[Dict]) -> Dict:
    total = len(dataset)
    page_hits = 0
    num_total, num_correct = 0, 0
    trap_total, trap_abstained = 0, 0
    total_latency = 0.0
    total_in_tokens, total_out_tokens = 0, 0

    for item in dataset:
        t0 = time.time()
        state = orchestrator.run(item["question"], verbose=False)
        total_latency += time.time() - t0
        total_in_tokens += state.input_tokens
        total_out_tokens += state.output_tokens

        report = state.final_report
        assert report is not None

        if item.get("is_trap", False):
            trap_total += 1
            if report.status == "INSUFFICIENT_EVIDENCE":
                trap_abstained += 1
        else:
            gold_pages = set(item.get("gold_pages", []))
            pred_pages = {c.page for c in report.citations}
            if gold_pages & pred_pages:
                page_hits += 1
            if item.get("gold_numeric") is not None:
                num_total += 1
                if is_numeric_close(report.numeric_value, item["gold_numeric"]):
                    num_correct += 1

    non_trap = max(total - trap_total, 1)
    return {
        "name": "Ours (ESG-Verifier)",
        "page_hit_rate": page_hits / non_trap * 100,
        "numeric_acc": (num_correct / num_total * 100) if num_total else 0.0,
        "trap_abstention_rate": (trap_abstained / trap_total * 100) if trap_total else 0.0,
        "avg_latency_s": total_latency / max(total, 1),
        "avg_in_tokens": total_in_tokens / max(total, 1),
        "avg_out_tokens": total_out_tokens / max(total, 1),
    }


def export_markdown_report(metrics_list: List[Dict], output_path: str):
    lines = [
        "# ESG-Verifier 离线评测对比报表 (EvalBench)\n",
        "| 评测方案 | 证据页码命中率 | 复杂数值准确率 | 陷阱题拒答率 | 平均耗时 (s) | 平均 Input Tokens | 平均 Output Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in metrics_list:
        lines.append(
            f"| **{m['name']}** | {m['page_hit_rate']:.1f}% | {m['numeric_acc']:.1f}% | "
            f"{m['trap_abstention_rate']:.1f}% | {m['avg_latency_s']:.2f} | "
            f"{m['avg_in_tokens']:.0f} | {m['avg_out_tokens']:.0f} |"
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EvalBench] 评测报表已导出至: {output_path}")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="ESG-Verifier 离线评测基准")
    parser.add_argument("--pdf", required=True, help="待评测 ESG PDF 路径")
    parser.add_argument("--dataset", required=True, help="评测集 JSONL 路径")
    parser.add_argument("--output", default="eval/report.md", help="Markdown 报表输出路径")
    args = parser.parse_args()

    llm_client = OpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    )
    emb_client = (
        OpenAI(
            api_key=os.getenv("EMBEDDING_API_KEY"),
            base_url=os.getenv("EMBEDDING_BASE_URL"),
        )
        if os.getenv("EMBEDDING_API_KEY")
        else None
    )

    doc_parser = ESGDocumentParser()
    chunks = doc_parser.parse(args.pdf)
    retriever = HybridRetriever(
        chunks=chunks,
        embedding_client=emb_client,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    )
    orchestrator = ESGAgentOrchestrator(
        retriever=retriever,
        client=llm_client,
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
    )

    dataset = load_dataset(args.dataset)
    ours_metrics = evaluate_ours(orchestrator, dataset)
    export_markdown_report([ours_metrics], args.output)


if __name__ == "__main__":
    main()