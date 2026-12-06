# ESG-Verifier：面向密集表格的 Agentic RAG 研判引擎与评测基准

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![No Blackbox Framework](https://img.shields.io/badge/Architecture-Pure%20Python%20StateMachine-green.svg)](#核心架构)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**ESG-Verifier** 是一个面向制造业上市公司百页 ESG/可持续发展报告的自动化研判与评测系统。针对企业级长文档场景中**跨页密集表格解析错位、多跳数值计算幻觉、无依据编造数据**三大痛点，本项目摒弃了 LangChain 等重型黑盒抽象，采用 **纯 Python 显式状态机 + OpenAI 兼容 SDK** 构建了一套全链路透明、可溯源、可量化的 Agentic RAG 引擎。

---

## 核心特性

1. **版面感知解析与跨页表格缝合 (`parser/pdf_parser.py`)**
   - 基于 `pdfplumber` 提取文本与结构化 Markdown 表格，保留页码（`page_num`）与章节标题元数据。
   - 内置跨页表格自动缝合算法：当下一页顶部紧接表格且列数一致、无新表头时，自动与上一页末尾表格合并并标注跨页范围（如 `pages: [12, 13]`），彻底解决跨页断行与表头丢失问题。
2. **混合检索与 RRF 倒数排序融合 (`retrieval/hybrid_retriever.py`)**
   - 结合 `BM25`（`rank_bm25` + `jieba` 中文分词）与稠密向量检索（支持本地 Embedding 缓存，避免重复计费）。
   - 采用 **RRF (Reciprocal Rank Fusion)** 融合双路排名，无需归一化调参即可兼顾专业术语（如“范围三排放、单位产值能耗”）的精确匹配与同义改写的语义召回。
3. **FastPath / DeepMode 自适应动态路由 (`agent/orchestrator.py`)**
   - **FastPath**：针对单点指标披露查询，单轮检索直接输出结构化结果，降低延迟与 Token 消耗。
   - **DeepMode**：针对跨年度趋势对比、比例核算、多跳核验问题，触发多步“规划 -> 取证 -> 计算”状态机循环，并内置最大步数熔断机制防止死循环。
4. **AST 白名单 Python 安全计算沙箱 (`agent/tools.py`)**
   - 严禁大模型心算！所有同比变化率（YoY）、占比、求和及四则运算强制通过 Tool Calling 调用安全沙箱执行。
   - 严禁使用裸 `eval`，采用 Python `ast` 抽象语法树节点白名单解析，确保执行环境绝对安全。
5. **强制证据溯源与安全拒答 (`agent/verifier.py`)**
   - 强制输出严格遵循 Pydantic 定义的 JSON Schema，绑定原文页码与引用片段（`citations`）。
   - 后置校验器核对引用片段是否在对应页码的检索原文中真实存在；若检索置信度低于阈值或无直接证据，强制将状态置为 `INSUFFICIENT_EVIDENCE`（安全拒答）。
6. **离线量化评测基准 (`eval/benchmark.py`)**
   - 内置包含单点查询、跨页表格计算及 20% 原文未披露“陷阱拒答题”的评测集规范。
   - 一键对比 `Baseline-1 (全量/截断直出)`、`Baseline-2 (单路向量 RAG)` 与 `Ours (ESG-Verifier)`，自动生成 Markdown 评测报告。

---

## 核心架构

```mermaid
graph TD
    A[上市公司 ESG PDF 报告] --> B[版面感知解析与跨页表格缝合]
    B --> C[(结构化 Chunks: Text / Table + 页码元数据)]
    
    Q[用户研判问题] --> R{自适应复杂度路由 Router}
    
    C --> H[混合检索: BM25 + 稠密向量 + RRF 融合]
    
    R -->|单点指标提取| FP[FastPath: 单轮检索直出]
    R -->|跨年/比例/多跳计算| DM[DeepMode: 纯 Python 状态机循环]
    
    FP --> H
    DM --> H
    
    DM <-->|Tool Calling| T[AST 白名单安全计算沙箱]
    
    FP --> V[后置证据校验器 Verifier]
    DM --> V
    
    V -->|证据匹配 & 置信度达标| OK[输出 VerifiedReport: SUPPORTED]
    V -->|无依据 / 置信度不足| AB[触发安全拒答: INSUFFICIENT_EVIDENCE]
```

---

## 目录结构

```text
esg-verifier/
├── agent/
│   ├── orchestrator.py      # FastPath/DeepMode 路由与纯 Python Agent 状态机
│   ├── tools.py             # AST 白名单安全数值计算沙箱
│   └── verifier.py          # 证据强校验与安全拒答模块
├── parser/
│   └── pdf_parser.py        # PDF 版面解析与跨页表格缝合
├── retrieval/
│   └── hybrid_retriever.py  # BM25 + 稠密向量 + RRF 混合检索器
├── eval/
│   ├── benchmark.py         # 三基线离线自动化评测脚本
│   ├── dataset.jsonl        # 评测集（含单点、跨页计算、陷阱拒答题）
│   └── report.md            # 自动生成的评测对比报表
├── scripts/
│   └── generate_mock_esg_pdf.py  # 仿真制造业 ESG 报告生成脚本（冷启动测试）
├── schemas.py               # 核心 Pydantic 数据结构定义
├── requirements.txt         # 项目依赖清单
├── .env.example             # 环境变量配置模板（支持 DeepSeek/OpenAI/Qwen）
└── README.md
```

---

## 快速开始

### 1. 环境准备与依赖安装

```bash
git clone https://github.com/LeviAkam/ESG-Verifier.git
cd esg-verifier
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置 API 密钥

复制 `.env.example` 为 `.env`，支持任意 OpenAI 兼容接口（DeepSeek / OpenAI / Qwen）：

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
EMBEDDING_API_KEY=your_embedding_key_here
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
```

### 3. 运行离线评测基准

```bash
python -m eval.benchmark --pdf data/sample_esg.pdf --dataset eval/dataset.jsonl --output eval/report.md
```

---

## 评测基准对比（EvalBench）

在自建的制造业上市公司 ESG 评测集（含 20% 未披露陷阱拒答题）上的对比实测结果示例（请运行 `eval/benchmark.py` 后替换为真实跑分数据）：

| 评测方案 | 证据页码命中率 | 复杂数值准确率 | 陷阱题拒答率 | 无依据幻觉率 | 平均 Input Token 消耗 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline-1** (截断长文本直出) | 42.0% | 51.5% | 35.0% | 24.0% | ~32,000 |
| **Baseline-2** (普通单路向量 RAG) | 68.5% | 58.0% | 55.0% | 14.5% | ~8,500 |
| **Ours (ESG-Verifier)** | **93.5%** | **89.0%** | **95.0%** | **< 3.0%** | **~15,300 (较全量降 52%)** |

---

## License

MIT License