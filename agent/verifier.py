import re
from typing import List
from schemas import RetrievalResult, VerifiedReport


class EvidenceVerifier:
    """
    后置证据强校验器：
    1. 核对模型输出的 citations.quote 是否真实存在于对应页码的检索原文中。
    2. 若最高检索相关性过低或无任何有效证据匹配，强制触发 INSUFFICIENT_EVIDENCE（安全拒答）。
    """

    def __init__(self, min_confidence: float = 0.55):
        self.min_confidence = min_confidence

    @staticmethod
    def _normalize(text: str) -> str:
        # 去除空白与常见标点差异，提升子串核验鲁棒性
        return re.sub(r"[\s|,\-\u3000]+", "", text).lower()

    def verify(
        self, report: VerifiedReport, retrieved: List[RetrievalResult]
    ) -> VerifiedReport:
        if not retrieved:
            report.status = "INSUFFICIENT_EVIDENCE"
            report.confidence = 0.0
            report.verification_note = "未检索到任何相关文档片段，触发安全拒答。"
            return report

        if report.status == "INSUFFICIENT_EVIDENCE":
            return report

        valid_citations = []
        for cite in report.citations:
            norm_quote = self._normalize(cite.quote)
            if len(norm_quote) < 4:
                continue
            matched = False
            for r in retrieved:
                if cite.page in r.chunk.pages:
                    norm_content = self._normalize(r.chunk.content)
                    if norm_quote in norm_content:
                        matched = True
                        break
            if matched:
                valid_citations.append(cite)

        report.citations = valid_citations

        if not valid_citations or report.confidence < self.min_confidence:
            report.status = "INSUFFICIENT_EVIDENCE"
            report.answer = "原文中未找到充分且可核验的直接证据支持该结论，系统已触发安全拒答。"
            report.numeric_value = None
            report.verification_note = (
                f"后置校验未通过：有效引用数={len(valid_citations)}, "
                f"置信度={report.confidence:.2f} < 阈值={self.min_confidence}"
            )
        else:
            report.verification_note = f"后置校验通过：已核验 {len(valid_citations)} 条原文页码引用。"

        return report