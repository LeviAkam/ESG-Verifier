import re
from typing import List, Optional, Tuple
import pdfplumber
from schemas import Chunk


class ESGDocumentParser:
    """
    面向制造业 ESG 报告的版面感知 PDF 解析器。
    核心能力：
    1. 提取正文文本与章节标题，保留精确页码。
    2. 提取表格并转换为 Markdown 格式。
    3. 跨页表格自动缝合：检测相邻两页末尾与顶部的表格，若列数一致且无重复表头，自动合并并标注 pages: [p1, p2]。
    """

    def __init__(self, max_text_chunk_len: int = 600, overlap: int = 100):
        self.max_text_chunk_len = max_text_chunk_len
        self.overlap = overlap
        self.section_pattern = re.compile(
            r"^(第[一二三四五六七八九十\d]+[章节部分]|[\d]+\.[\d]*\s+\S+|[一二三四五六七八九十]+、\S+)"
        )

    def _clean_cell(self, cell: Optional[str]) -> str:
        if not cell:
            return ""
        return re.sub(r"\s+", " ", str(cell)).strip()

    def _table_to_markdown(self, rows: List[List[str]]) -> str:
        if not rows:
            return ""
        cleaned_rows = [[self._clean_cell(c) for c in row] for row in rows]
        # 过滤全空行
        cleaned_rows = [r for r in cleaned_rows if any(r)]
        if not cleaned_rows:
            return ""

        header = cleaned_rows[0]
        sep = ["---"] * len(header)
        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in cleaned_rows[1:]:
            # 对齐列数
            padded = row + [""] * (len(header) - len(row))
            md_lines.append("| " + " | ".join(padded[: len(header)]) + " |")
        return "\n".join(md_lines)

    def _is_same_header(self, row1: List[str], row2: List[str]) -> bool:
        c1 = [self._clean_cell(c) for c in row1]
        c2 = [self._clean_cell(c) for c in row2]
        return c1 == c2

    def _split_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.max_text_chunk_len:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.max_text_chunk_len
            chunks.append(text[start:end])
            start += self.max_text_chunk_len - self.overlap
        return chunks

    def parse(self, pdf_path: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        current_section = "总览"
        chunk_idx = 0

        # 暂存跨页表格状态: (rows, pages, section, bbox_bottom_ratio)
        pending_table: Optional[Tuple[List[List[str]], List[int], str]] = None

        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                page_height = page.height or 1.0
                tables = page.find_tables()
                raw_tables = [t.extract() for t in tables]

                # 1. 处理跨页表格缝合逻辑
                stitched_first_table = False
                if pending_table is not None and tables:
                    first_table_obj = tables[0]
                    first_rows = raw_tables[0]
                    top_ratio = first_table_obj.bbox[1] / page_height

                    prev_rows, prev_pages, prev_section = pending_table
                    # 判定条件：新页首个表格位于页面上部（top_ratio < 0.25）且列数一致
                    if (
                        top_ratio < 0.25
                        and first_rows
                        and len(first_rows[0]) == len(prev_rows[0])
                    ):
                        # 若下一页重复了表头，则去重后拼接；否则直接拼接数据行
                        if self._is_same_header(prev_rows[0], first_rows[0]):
                            merged_rows = prev_rows + first_rows[1:]
                        else:
                            merged_rows = prev_rows + first_rows
                        pending_table = (merged_rows, prev_pages + [page_idx], prev_section)
                        stitched_first_table = True
                    else:
                        # 无法缝合，先落盘上一页的挂起表格
                        md = self._table_to_markdown(prev_rows)
                        if md:
                            chunks.append(
                                Chunk(
                                    chunk_id=f"table_{chunk_idx}",
                                    content=md,
                                    chunk_type="table",
                                    pages=prev_pages,
                                    section=prev_section,
                                )
                            )
                            chunk_idx += 1
                        pending_table = None
                elif pending_table is not None and not tables:
                    # 本页无表格，落盘上一页挂起表格
                    prev_rows, prev_pages, prev_section = pending_table
                    md = self._table_to_markdown(prev_rows)
                    if md:
                        chunks.append(
                            Chunk(
                                chunk_id=f"table_{chunk_idx}",
                                content=md,
                                chunk_type="table",
                                pages=prev_pages,
                                section=prev_section,
                            )
                        )
                        chunk_idx += 1
                    pending_table = None

                # 2. 提取正文并更新当前章节标题
                text = page.extract_text() or ""
                for line in text.splitlines():
                    line_s = line.strip()
                    if self.section_pattern.match(line_s) and len(line_s) < 40:
                        current_section = line_s

                for piece in self._split_text(text):
                    chunks.append(
                        Chunk(
                            chunk_id=f"text_{chunk_idx}",
                            content=piece,
                            chunk_type="text",
                            pages=[page_idx],
                            section=current_section,
                        )
                    )
                    chunk_idx += 1

                # 3. 处理本页剩余表格
                start_t_idx = 1 if stitched_first_table else 0
                for t_i in range(start_t_idx, len(tables)):
                    t_obj = tables[t_i]
                    t_rows = raw_tables[t_i]
                    bottom_ratio = t_obj.bbox[3] / page_height

                    # 若为本页最后一个表格且贴近页面底部，暂存以等待下一页缝合
                    if t_i == len(tables) - 1 and bottom_ratio > 0.78:
                        if pending_table is not None:
                            # 先落盘之前已缝合完成的表格
                            prev_rows, prev_pages, prev_section = pending_table
                            md = self._table_to_markdown(prev_rows)
                            if md:
                                chunks.append(
                                    Chunk(
                                        chunk_id=f"table_{chunk_idx}",
                                        content=md,
                                        chunk_type="table",
                                        pages=prev_pages,
                                        section=prev_section,
                                    )
                                )
                                chunk_idx += 1
                        pending_table = (t_rows, [page_idx], current_section)
                    else:
                        md = self._table_to_markdown(t_rows)
                        if md:
                            chunks.append(
                                Chunk(
                                    chunk_id=f"table_{chunk_idx}",
                                    content=md,
                                    chunk_type="table",
                                    pages=[page_idx],
                                    section=current_section,
                                )
                            )
                            chunk_idx += 1

        # 文档结束，落盘最后挂起的表格
        if pending_table is not None:
            prev_rows, prev_pages, prev_section = pending_table
            md = self._table_to_markdown(prev_rows)
            if md:
                chunks.append(
                    Chunk(
                        chunk_id=f"table_{chunk_idx}",
                        content=md,
                        chunk_type="table",
                        pages=prev_pages,
                        section=prev_section,
                    )
                )

        return chunks