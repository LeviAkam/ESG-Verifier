from typing import List, Literal, Optional, Dict, Any
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """文档解析后的最小检索单元（文本段落或 Markdown 表格）"""
    chunk_id: str = Field(..., description="唯一分块 ID")
    content: str = Field(..., description="文本内容或 Markdown 格式表格")
    chunk_type: Literal["text", "table"] = Field(..., description="分块类型")
    pages: List[int] = Field(..., description="来源页码列表，跨页表格包含多个页码如 [12, 13]")
    section: str = Field(default="Unknown", description="所属章节标题")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="附加元数据")


class RetrievalResult(BaseModel):
    """单条混合检索命中结果"""
    chunk: Chunk
    rrf_score: float = Field(..., description="RRF 融合得分")
    bm25_rank: Optional[int] = Field(default=None, description="BM25 召回排名")
    dense_rank: Optional[int] = Field(default=None, description="稠密向量召回排名")


class Citation(BaseModel):
    """强制证据溯源引用"""
    page: int = Field(..., description="证据所在页码")
    quote: str = Field(..., description="原文精确引用片段")


class VerifiedReport(BaseModel):
    """最终输出的强校验结构化研判报告"""
    answer: str = Field(..., description="自然语言研判结论")
    numeric_value: Optional[float] = Field(default=None, description="核心核算数值（若有）")
    unit: Optional[str] = Field(default=None, description="数值单位（如 吨CO2e、%）")
    citations: List[Citation] = Field(default_factory=list, description="原文页码与引用证据")
    confidence: float = Field(..., ge=0.0, le=1.0, description="综合置信度 [0, 1]")
    status: Literal["SUPPORTED", "INSUFFICIENT_EVIDENCE"] = Field(
        ..., description="证据充分性状态，不足时强制拒答"
    )
    route_used: Literal["FastPath", "DeepMode"] = Field(..., description="本次研判使用的路由模式")
    verification_note: Optional[str] = Field(default=None, description="后置校验器备注信息")


class AgentState(BaseModel):
    """纯 Python 显式 Agent 状态机上下文"""
    question: str
    route: Literal["FastPath", "DeepMode"] = "FastPath"
    step: int = 0
    max_steps: int = 5
    retrieved_results: List[RetrievalResult] = Field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    final_report: Optional[VerifiedReport] = None