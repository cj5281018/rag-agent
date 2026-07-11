"""文档解析器 —— 对应 Java 的 core/parser/ 包 + DocumentParserSelector

通过 LlamaIndex 读取器 + 原生库支持多种格式。
每个解析器返回 ParsedDocument（List[Block]）。

Java 来源:
    - core/parser/DocumentParser.java（接口）
    - core/parser/ParserType.java, DocumentParserSelector.java
    - core/parser/TikaDocumentParser.java
    - core/parser/MarkdownDocumentParser.java
    - core/parser/CsvDocumentParser.java
    - core/parser/excel/ExcelDocumentParser.java
    - core/parser/image/ImageDocumentParser.java
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from app.models.chunk import (
    AssetRef, Block, BlockType, CodeBlock, HeadingBlock,
    ImageBlock, ListBlock, ParagraphBlock, ParsedDocument,
    Provenance, TableBlock,
)

logger = logging.getLogger(__name__)


# ==================== 解析器注册表 ====================


class ParserRegistry:
    """解析器注册表 —— 对应 Java 的 DocumentParserSelector，按文件扩展名分发"""

    def __init__(self):
        """初始化解析器注册表"""
        self._parsers: dict[str, DocumentParser] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """注册默认的解析器"""
        self.register(SimpleTextParser())
        self.register(MarkdownParser())
        self.register(CsvParser())
        self.register(ExcelParser())
        # 基于 LlamaIndex 的解析器（延迟加载）
        self.register(LlamaIndexParser())

    def register(self, parser: "DocumentParser") -> None:
        """注册解析器"""
        for ext in parser.supported_extensions():
            self._parsers[ext.lower()] = parser

    def get_parser(self, file_path: str) -> "DocumentParser | None":
        """根据文件扩展名获取对应的解析器"""
        ext = os.path.splitext(file_path)[1].lower()
        parser = self._parsers.get(ext)
        if parser:
            return parser
        # 使用 LlamaIndex 作为兜底解析器（处理 .docx, .html, .htm 等）
        return self._parsers.get(".pdf") if ext in (".docx", ".html", ".htm") else None


# ==================== 解析器接口 ====================


class DocumentParser:
    """文档解析器接口 —— 对应 Java 的 DocumentParser"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """返回支持的扩展名列表"""
        return []

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """将文档解析为包含 Block 列表的 ParsedDocument"""
        raise NotImplementedError


# ==================== 纯文本解析器 ====================


class SimpleTextParser(DocumentParser):
    """纯文本解析器"""
    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".txt", ".text"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """解析纯文本文件"""
        text = self._read_content(file_path, content)
        blocks = self._text_to_blocks(text)

        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=text,
        )

    @staticmethod
    def _read_content(file_path: str, content: bytes | None = None) -> str:
        """读取文件内容"""
        if content:
            return content.decode("utf-8", errors="replace")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    @staticmethod
    def _text_to_blocks(text: str) -> list[Block]:
        """启发式：按双换行将文本分割为段落块"""
        blocks: list[Block] = []
        paras = re.split(r"\n\s*\n", text.strip())
        for para in paras:
            para = para.strip()
            if not para:
                continue
            blocks.append(ParagraphBlock(
                id=str(uuid.uuid4()),
                text=para,
            ))
        return blocks


# ==================== Markdown 解析器 ====================


class MarkdownParser(DocumentParser):
    """Markdown 解析器 —— 对应 Java 的 MarkdownDocumentParser，使用类似 CommonMark AST 的解析"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".md", ".markdown"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """解析 Markdown 文件"""
        raw = self._read_content(file_path, content)
        blocks = self._parse_markdown(raw)

        # 从第一个 H1 提取标题
        title = Path(file_path).stem
        for b in blocks:
            if isinstance(b, HeadingBlock) and b.level == 1:
                title = b.text
                break

        return ParsedDocument(
            title=title,
            blocks=blocks,
            fallback_text=raw,
        )

    @staticmethod
    def _read_content(file_path: str, content: bytes | None = None) -> str:
        """读取文件内容"""
        if content:
            return content.decode("utf-8", errors="replace")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _parse_markdown(self, text: str) -> list[Block]:
        """逐行 Markdown 解析器，生成类型化的 Block

        这是 Java 基于 CommonMark 解析器的简化版本。
        处理标题、代码围栏、列表、表格（GFM）、图片和段落
        """
        blocks: list[Block] = []
        lines = text.split("\n")
        i = 0

        while i < len(lines):
            line = lines[i]

            # 标题
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                level = len(heading_match.group(1))
                content = heading_match.group(2).strip()
                blocks.append(HeadingBlock(
                    id=str(uuid.uuid4()),
                    level=level,
                    text=content,
                    provenance=Provenance(source="markdown"),
                ))
                i += 1
                continue

            # 代码围栏
            if line.startswith("```"):
                fence_text = [line]
                lang = line[3:].strip()
                i += 1
                while i < len(lines) and not lines[i].startswith("```"):
                    fence_text.append(lines[i])
                    i += 1
                if i < len(lines):
                    fence_text.append(lines[i])  # 结尾 ```
                    i += 1

                code = "\n".join(fence_text[1:-1])  # 不含围栏的内容
                blocks.append(CodeBlock(
                    id=str(uuid.uuid4()),
                    language=lang,
                    code=code,
                    provenance=Provenance(source="markdown"),
                ))
                continue

            # 表格（GFM）
            if line.startswith("|") and "|" in line:
                table_lines: list[str] = []
                while i < len(lines) and lines[i].startswith("|"):
                    table_lines.append(lines[i])
                    i += 1
                table_blocks = self._parse_table(table_lines)
                blocks.extend(table_blocks)
                continue

            # 无序列表
            if re.match(r"^[\s]*[-*+]\s+", line):
                list_items: list[str] = []
                ordered = False
                while i < len(lines) and re.match(r"^[\s]*[-*+]\s+", lines[i]):
                    item = re.sub(r"^[\s]*[-*+]\s+", "", lines[i]).strip()
                    list_items.append(item)
                    i += 1
                blocks.append(ListBlock(
                    id=str(uuid.uuid4()),
                    items=list_items,
                    ordered=ordered,
                    provenance=Provenance(source="markdown"),
                ))
                continue

            # 有序列表
            ol_match = re.match(r"^\s*\d+[.)]\s+", line)
            if ol_match:
                list_items = []
                ordered = True
                while i < len(lines) and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                    item = re.sub(r"^\s*\d+[.)]\s+", "", lines[i]).strip()
                    list_items.append(item)
                    i += 1
                blocks.append(ListBlock(
                    id=str(uuid.uuid4()),
                    items=list_items,
                    ordered=ordered,
                    provenance=Provenance(source="markdown"),
                ))
                continue

            # 图片
            img_match = re.match(r"^!\[(.*)\]\(([^)]+)\)", line)
            if img_match:
                alt = img_match.group(1)
                url = img_match.group(2)
                blocks.append(ImageBlock(
                    id=str(uuid.uuid4()),
                    caption=alt,
                    asset_ref=AssetRef(url=url, description=alt),
                    provenance=Provenance(source="markdown"),
                ))
                i += 1
                continue

            # 空行：跳过
            if not line.strip():
                i += 1
                continue

            # 段落：收集文本直到遇到下一个标题/代码/表格/列表/空行
            para_lines: list[str] = []
            while i < len(lines):
                if (not lines[i].strip()
                        or lines[i].startswith("#")
                        or lines[i].startswith("```")
                        or lines[i].startswith("|")
                        or re.match(r"^[\s]*[-*+]\s+", lines[i])
                        or re.match(r"^\s*\d+[.)]\s+", lines[i])):
                    break
                para_lines.append(lines[i])
                i += 1

            if para_lines:
                blocks.append(ParagraphBlock(
                    id=str(uuid.uuid4()),
                    text="\n".join(para_lines).strip(),
                    provenance=Provenance(source="markdown"),
                ))

        return blocks

    @staticmethod
    def _parse_table(table_lines: list[str]) -> list[Block]:
        """解析 GFM 表格行生成 TableBlock"""
        if len(table_lines) < 2:
            return []

        headers = [h.strip() for h in table_lines[0].strip("|").split("|")]

        # 跳过分隔行（|---|）
        rows: list[list[str]] = []
        for line in table_lines[2:]:
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append(cells)

        return [TableBlock(
            id=str(uuid.uuid4()),
            headers=headers,
            rows=rows,
            provenance=Provenance(source="markdown"),
        )]


# ==================== CSV 解析器 ====================


class CsvParser(DocumentParser):
    """CSV 解析器 —— 对应 Java 的 CsvDocumentParser"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".csv"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """解析 CSV 文件"""
        raw_text, rows = self._read_csv(file_path, content)

        if not rows:
            return ParsedDocument(title=Path(file_path).stem, fallback_text=raw_text)

        headers = rows[0]
        data_rows = rows[1:] if len(rows) > 1 else []

        blocks: list[Block] = [TableBlock(
            id=str(uuid.uuid4()),
            headers=headers,
            rows=data_rows,
            provenance=Provenance(source="csv"),
        )]

        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=raw_text,
        )

    @staticmethod
    def _read_csv(file_path: str, content: bytes | None = None) -> tuple[str, list[list[str]]]:
        """读取 CSV 内容"""
        if content:
            text = content.decode("utf-8", errors="replace")
            reader = csv.reader(io.StringIO(text))
            return text, list(reader)
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
            reader = csv.reader(io.StringIO(text))
            return text, list(reader)


# ==================== Excel 解析器 ====================


class ExcelParser(DocumentParser):
    """Excel 解析器 —— 对应 Java 的 ExcelDocumentParser，将工作表转为 TableBlock"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".xlsx", ".xls"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """解析 Excel 文件"""
        try:
            import openpyxl
        except ImportError:
            logger.warning("未安装 openpyxl，无法解析 Excel: %s", file_path)
            return ParsedDocument(title=Path(file_path).stem)

        if content:
            wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        else:
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)

        blocks: list[Block] = []
        text_parts: list[str] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            sheet_rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                sheet_rows.append(cells)
                text_parts.append("\t".join(cells))

            if sheet_rows:
                headers = sheet_rows[0]
                data = sheet_rows[1:] if len(sheet_rows) > 1 else []
                blocks.append(TableBlock(
                    id=str(uuid.uuid4()),
                    headers=headers,
                    rows=data,
                    metadata={"sheet": sheet_name},
                ))

        wb.close()

        fallback = "\n".join(text_parts)
        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=fallback,
        )


# ==================== 基于 LlamaIndex 的解析器 ====================


class LlamaIndexParser(DocumentParser):
    """基于 LlamaIndex 的文档解析器 —— 延迟加载，用于 PDF、DOCX、HTML

    LlamaIndex 不可用时回退到直接提取原始文本。
    支持配置外部 OCR API（如 PaddleOCR 云服务）用于图片型 PDF。
    """

    _ocr_config: dict | None = None

    @classmethod
    def set_ocr_config(cls, config: dict | None) -> None:
        """设置 OCR API 配置"""
        cls._ocr_config = config

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".pdf", ".docx", ".html", ".htm"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """使用 LlamaIndex 解析文档"""
        text = self._extract_text(file_path, content)
        if not text.strip():
            return ParsedDocument(title=Path(file_path).stem)

        blocks = self._text_to_paragraphs(text)

        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=text,
        )

    # ── PDF 提取器包装 ──────────────────────────

    @staticmethod
    def _merge_table_footers(text: str) -> str:
        """将 HTML/Markdown 表格后紧跟的短字段行合并到表格末尾

        解决发票类文档中「收款人/复核/开票人」等表尾字段被分块
        拆开的问题。匹配 `</table>` 后紧跟的短字段行，合并到同一段落：

        </table>\n\n收款人：蔡翔\n\n复核：李晶
        → </table>\n\n收款人：蔡翔\n复核：李晶
        """
        pattern = re.compile(
            r'(</table>)\s*\n\s*'
            r'((?:[一-鿿\w]+[：:][^\n]{1,30}\s*\n?\s*)+)',
            re.MULTILINE,
        )

        def _merge(m: re.Match) -> str:
            table_end = m.group(1)
            fields = re.sub(r'\n\s*\n', '\n', m.group(2).strip())
            return f'{table_end}\n\n{fields}'

        return pattern.sub(_merge, text)

    @staticmethod
    def _pdf_to_images(file_path: str, content: bytes | None = None,
                       max_pages: int = 3, dpi: int = 150) -> list:
        """将 PDF 渲染为 PNG 图片列表（使用 PyMuPDF）"""
        import fitz
        images: list[bytes] = []

        if content:
            doc = fitz.open(stream=content, filetype="pdf")
        else:
            doc = fitz.open(file_path)

        try:
            for i in range(min(len(doc), max_pages)):
                pix = doc[i].get_pixmap(dpi=dpi)
                images.append(pix.tobytes("png"))
        finally:
            doc.close()

        return images

    @classmethod
    def _try_ocr(cls, file_path: str, content: bytes | None = None) -> str:
        """OCR 回退 — 调用 PaddleOCR AI Studio 云服务

        流程: 提交作业 → 轮询状态 → 下载 JSONL → 提取 Markdown 文本
        """
        import httpx
        import tempfile
        import time

        ocr_config = getattr(cls, "_ocr_config", None)
        if not ocr_config:
            return ""

        api_url = ocr_config.get("api_url", "")
        api_token = ocr_config.get("api_token", "")
        model = ocr_config.get("model", "")
        if not api_url or not api_token:
            return ""

        all_texts: list[str] = []
        tmp_file = None

        try:
            # 1. 准备文件：内存 bytes 写入临时文件
            headers = {"Authorization": f"Bearer {api_token}"}

            if content:
                tmp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                tmp_file.write(content)
                tmp_file.flush()
                job_file_path = tmp_file.name
            else:
                job_file_path = file_path

            if not os.path.exists(job_file_path):
                return ""

            # 2. 提交 OCR 作业（multipart form-data）
            data = {
                "model": model,
                "optionalPayload": json.dumps({
                    "useDocOrientationClassify": False,
                    "useDocUnwarping": False,
                    "useChartRecognition": False,
                }),
            }

            with open(job_file_path, "rb") as f:
                files = {"file": (os.path.basename(file_path), f, "application/pdf")}
                resp = httpx.post(
                    api_url, headers=headers, data=data, files=files, timeout=60,
                )

            if resp.status_code != 200:
                logger.warning("OCR 作业提交失败 (%d): %s", resp.status_code, resp.text[:200])
                return ""

            job_data = resp.json().get("data", {})
            job_id = job_data.get("jobId", "")
            if not job_id:
                logger.warning("OCR 未返回 jobId")
                return ""

            logger.info("OCR 作业已提交: %s", job_id)

            # 3. 轮询等待结果
            for attempt in range(60):  # 最多 5 分钟
                time.sleep(5)
                r = httpx.get(f"{api_url}/{job_id}", headers=headers, timeout=15)
                if r.status_code != 200:
                    continue

                jd = r.json().get("data", {})
                state = jd.get("state", "")

                if state == "done":
                    jsonl_url = jd.get("resultUrl", {}).get("jsonUrl", "")
                    break
                elif state == "failed":
                    logger.warning("OCR 作业失败: %s", jd.get("errorMsg", ""))
                    return ""
                elif state == "running":
                    try:
                        pro = jd["extractProgress"]
                        logger.debug("OCR 进度: %s/%s", pro.get("extractedPages", "?"), pro.get("totalPages", "?"))
                    except KeyError:
                        pass
                # pending: continue polling
            else:
                logger.warning("OCR 作业超时: %s", job_id)
                return ""

            # 4. 下载 JSONL 结果
            if not jsonl_url:
                return ""

            r = httpx.get(jsonl_url, timeout=30, follow_redirects=True)
            r.raise_for_status()

            for line in r.text.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    res = json.loads(line).get("result", {})
                    for lr in res.get("layoutParsingResults", []):
                        md_text = lr.get("markdown", {}).get("text", "")
                        if md_text.strip():
                            all_texts.append(md_text)
                except json.JSONDecodeError:
                    pass

            result = "\n\n".join(all_texts)
            result = cls._merge_table_footers(result)
            cn = sum(1 for c in result if '一' <= c <= '鿿')
            logger.info("OCR API 提取 PDF: %d 字符, %d 中文字符", len(result), cn)
            return result

        except ImportError:
            logger.debug("httpx/requests 不可用，跳过 OCR")
            return ""
        except Exception as e:
            logger.debug("OCR API 调用失败: %s", e)
            return ""
        finally:
            if tmp_file:
                try:
                    os.unlink(tmp_file.name)
                except OSError:
                    pass

    @staticmethod
    def _try_pdfplumber(file_path: str, content: bytes | None = None) -> str:
        """pdfplumber — 对中文 PDF 和表格类最好"""
        import pdfplumber
        buffer = io.BytesIO(content) if content else None
        texts: list[str] = []
        pdf = pdfplumber.open(buffer or file_path)
        try:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
        finally:
            pdf.close()
        return "\n".join(texts)

    @staticmethod
    def _try_pdfminer(file_path: str, content: bytes | None = None) -> str:
        """pdfminer.six — 更好的 CJK 字符映射"""
        from pdfminer.high_level import extract_text
        if content:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            try:
                return extract_text(tmp_path)
            finally:
                os.unlink(tmp_path)
        return extract_text(file_path)

    @staticmethod
    def _try_pypdf(file_path: str, content: bytes | None = None) -> str:
        """pypdf — 基础回退"""
        import pypdf
        if content:
            reader = pypdf.PdfReader(io.BytesIO(content))
        else:
            reader = pypdf.PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _try_llamaindex(self, file_path: str, content: bytes | None = None) -> str:
        """LlamaIndex SimpleDirectoryReader"""
        try:
            return self._extract_with_llamaindex(file_path, content)
        except Exception:
            return ""

    def _extract_text(self, file_path: str, content: bytes | None = None) -> str:
        """多方法提取文本，选择质量最好的结果"""
        ext = os.path.splitext(file_path)[1].lower()

        # PDF: 优先使用专用提取器（对中文更好）
        if ext == ".pdf":
            results = []
            # pdfplumber → pdfminer → pypdf → LlamaIndex
            for method_name, method in [
                ("pdfplumber", self._try_pdfplumber),
                ("pdfminer", self._try_pdfminer),
                ("pypdf", self._try_pypdf),
                ("llamaindex", self._try_llamaindex),
                ("ocr", self._try_ocr),
            ]:
                try:
                    result = method(file_path, content)
                    if result and result.strip():
                        # 计算中文覆盖率来判断质量
                        cn_count = sum(1 for c in result if '一' <= c <= '鿿')
                        results.append((method_name, result, cn_count))
                        logger.debug("%s 提取 PDF: %d 字符, %d 中文字符", method_name, len(result), cn_count)
                except Exception:
                    pass

            if results:
                # 选择中文字符最多的结果
                results.sort(key=lambda x: x[2], reverse=True)
                best = results[0]
                if best[2] == 0:
                    # 所有方法都没有中文字符，选最长的
                    results.sort(key=lambda x: len(x[1]), reverse=True)
                    best = results[0]
                result = cls._merge_table_footers(best[1])
                logger.info("PDF 提取选用 %s: %d 字符, %d 中文字符", best[0], len(result), best[2])
                return result

            # 所有方法都失败了
            logger.warning("无法从 PDF 提取任何文本: %s", file_path)
            return ""

        # 非 PDF: 先 LlamaIndex 再回退
        try:
            return self._extract_with_llamaindex(file_path, content)
        except Exception as e:
            logger.debug("LlamaIndex 提取失败: %s", e)
        return self._extract_fallback(file_path, content)

    def _extract_with_llamaindex(self, file_path: str, _content: bytes | None = None) -> str:
        """使用 LlamaIndex SimpleDirectoryReader 进行健壮的文本提取"""
        from llama_index.core import SimpleDirectoryReader

        file_dir = os.path.dirname(file_path) or "."
        file_name = os.path.basename(file_path)

        reader = SimpleDirectoryReader(
            input_dir=file_dir,
            input_files=[file_path],
            required_exts=[os.path.splitext(file_path)[1]],
        )

        documents = reader.load_data()
        return "\n\n".join(doc.text for doc in documents if doc.text)

    @staticmethod
    def _extract_fallback(file_path: str, content: bytes | None = None) -> str:
        """最小回退方案：直接使用 pypdf 或 python-docx 提取"""
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            # 多层回退，从最好到最基础
            buffer = io.BytesIO(content) if content else None

            # 1. pdfplumber — 对中文 PDF 和表格类最好
            try:
                import pdfplumber
                texts = []
                opener = pdfplumber.open(buffer or file_path)
                for page in opener.pages:
                    t = page.extract_text()
                    if t:
                        texts.append(t)
                opener.close()
                result = "\n".join(texts)
                # 如果提取到了有效中文内容就返回
                if any('一' <= c <= '鿿' for c in result):
                    logger.debug("pdfplumber 成功提取 PDF: %d 个字符", len(result))
                    return result
            except Exception:
                pass

            # 2. pdfminer.six — 更好的 CJK 支持
            try:
                from pdfminer.high_level import extract_text
                result = extract_text(file_path) if not content else extract_text(buffer)
                if result and len(result.strip()) > 50:
                    logger.debug("pdfminer 成功提取 PDF: %d 个字符", len(result))
                    return result
            except Exception:
                pass

            # 3. pypdf — 基础回退
            try:
                import pypdf
                if buffer:
                    buffer.seek(0)
                    reader = pypdf.PdfReader(buffer)
                else:
                    reader = pypdf.PdfReader(file_path)
                result = "\n".join(page.extract_text() or "" for page in reader.pages)
                if result.strip():
                    logger.debug("pypdf 提取 PDF: %d 个字符", len(result))
                    return result
            except Exception:
                pass

            # 4. 所有方法都失败了 — 返回空
            logger.warning("无法从 PDF 提取文本: %s", file_path)
            return ""

        if ext == ".docx":
            try:
                import docx
                if content:
                    doc = docx.Document(io.BytesIO(content))
                else:
                    doc = docx.Document(file_path)
                return "\n".join(p.text for p in doc.paragraphs)
            except Exception:
                pass

        if ext in (".html", ".htm"):
            try:
                if content:
                    text = content.decode("utf-8", errors="replace")
                else:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read()
                # 去除 HTML 标签
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text)
                return text.strip()
            except Exception:
                pass

        # 终极回退：作为文本读取
        if content:
            return content.decode("utf-8", errors="replace")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    @staticmethod
    def _text_to_paragraphs(text: str) -> list[Block]:
        """启发式：将提取的文本分割为段落块"""
        blocks: list[Block] = []
        paras = re.split(r"\n\s*\n", text.strip())
        for para in paras:
            para = para.strip()
            if not para:
                continue
            blocks.append(ParagraphBlock(
                id=str(uuid.uuid4()),
                text=para,
            ))
        return blocks
