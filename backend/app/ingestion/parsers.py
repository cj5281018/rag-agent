"""文档解析器

- 非 PDF 格式 → 委托给 LlamaIndex SimpleDirectoryReader（自动处理 .md/.txt/.csv/.xlsx/.docx/.html）
- PDF 格式 → 保留五层回退：pdfplumber → pdfminer → pypdf → LlamaIndex → PaddleOCR
  取中文覆盖率最高的结果
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path

from app.models.chunk import (
    Block, ParagraphBlock, ParsedDocument,
)

logger = logging.getLogger(__name__)


# ==================== 解析器接口 ====================


class DocumentParser:
    """文档解析器基类"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return []

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        raise NotImplementedError


# ==================== 通用解析器（LlamaIndex 委托） ====================


class SimpleDirectoryParser(DocumentParser):
    """非 PDF 格式统一使用 LlamaIndex SimpleDirectoryReader"""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".md", ".markdown", ".txt", ".text", ".csv", ".xlsx", ".xls", ".docx", ".html", ".htm"]

    def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        """使用 SimpleDirectoryReader 解析文档"""
        text = self._extract_with_llamaindex(file_path, content)
        if not text or not text.strip():
            return ParsedDocument(title=Path(file_path).stem)

        blocks = self._text_to_paragraphs(text)
        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=text,
        )

    def _extract_with_llamaindex(self, file_path: str, content: bytes | None = None) -> str:
        """使用 LlamaIndex SimpleDirectoryReader 提取文本"""
        try:
            #  导入 LlamaIndex 相关模块
            from llama_index.core import SimpleDirectoryReader

            file_dir = os.path.dirname(file_path) or "."
            reader = SimpleDirectoryReader(
                input_dir=file_dir,
                input_files=[file_path],
            )
            documents = reader.load_data()
            return "\n\n".join(doc.text for doc in documents if doc.text)
        except Exception as e:
            logger.debug("LlamaIndex 提取失败: %s", e)
            return self._extract_fallback(file_path, content)

    @staticmethod
    def _extract_fallback(file_path: str, content: bytes | None = None) -> str:
        """最小回退：作为文本读取"""
        if content:
            return content.decode("utf-8", errors="replace")
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception:
            return ""

    @staticmethod
    def _text_to_paragraphs(text: str) -> list[Block]:
        """将文本按双换行分割为段落块"""
        blocks: list[Block] = []
        paras = re.split(r"\n\s*\n", text.strip())
        for para in paras:
            para = para.strip()
            if not para:
                continue
            blocks.append(ParagraphBlock(id=str(uuid.uuid4()), text=para))
        return blocks


# ==================== PDF 解析器（五层回退 + OCR） ====================


class PDFParser(DocumentParser):
    """PDF 解析器 —— 五层回退，中文覆盖率排序取最优

    回退链路: pdfplumber → pdfminer → pypdf → LlamaIndex → PaddleOCR 云服务
    """

    _ocr_config: dict | None = None

    @classmethod
    def set_ocr_config(cls, config: dict | None) -> None:
        cls._ocr_config = config

    @classmethod
    def supported_extensions(cls) -> list[str]:
        return [".pdf"]

    async def parse(self, file_path: str, content: bytes | None = None) -> ParsedDocument:
        text = await self._extract_text(file_path, content)
        if not text.strip():
            return ParsedDocument(title=Path(file_path).stem)

        blocks = self._text_to_paragraphs(text)
        return ParsedDocument(
            title=Path(file_path).stem,
            blocks=blocks,
            fallback_text=text,
        )

    # ── PDF 主提取 ──────────────────────────

    async def _extract_text(self, file_path: str, content: bytes | None = None) -> str:
        """多方法提取文本，优先 OCR（真实文本），否则按中文字数选最优

        同步方法（pdfplumber/pdfminer/pypdf/llamaindex）通过 asyncio.to_thread
        在线程池中执行，避免阻塞事件循环。
        OCR 方法使用 httpx.AsyncClient + asyncio.sleep 实现真正的异步轮询。
        """
        results: list[tuple[str, str, int, int]] = []  # (方法名, 文本, 中文字数, 总字符数)

        # 同步方法：在线程池中执行（不阻塞事件循环）
        for method_name, method in [
            ("pdfplumber", self._try_pdfplumber),
            ("pdfminer", self._try_pdfminer),
            ("pypdf", self._try_pypdf),
            ("llamaindex", self._try_llamaindex),
        ]:
            try:
                result = await asyncio.to_thread(method, file_path, content)
                if result and result.strip():
                    cn_count = sum(1 for c in result if '一' <= c <= '鿿')
                    results.append((method_name, result, cn_count, len(result)))
                    logger.debug("%s 提取 PDF: %d 字符, %d 中文字符",
                                 method_name, len(result), cn_count)
            except Exception:
                pass

        # OCR 方法：真正的异步（不阻塞事件循环）
        try:
            result = await self._try_ocr(file_path, content)
            if result and result.strip():
                cn_count = sum(1 for c in result if '一' <= c <= '鿿')
                results.append(("ocr", result, cn_count, len(result)))
                logger.debug("OCR 提取 PDF: %d 字符, %d 中文字符", len(result), cn_count)
        except Exception:
            pass

        if not results:
            logger.warning("无法从 PDF 提取任何文本: %s", file_path)
            return ""

        # OCR 提取的是真实文本（图像识别），优先选择
        # 场景：乱码 PDF 的 pdfplumber 可能"中文"计数更多，但全是垃圾字符
        ocr_results = [r for r in results if r[0] == "ocr"]
        if ocr_results and ocr_results[0][3] > 500:
            best = ocr_results[0]
            logger.info("PDF 选用 OCR（真实文本）: %d 字符, %d 中文字符", best[3], best[2])
        else:
            # 非 OCR 方法：按中文字数排序
            results.sort(key=lambda x: x[2], reverse=True)
            best = results[0]
            if best[2] == 0:
                results.sort(key=lambda x: x[3], reverse=True)
                best = results[0]
            logger.info("PDF 提取选用 %s: %d 字符, %d 中文字符", best[0], best[3], best[2])

        result = self._merge_table_footers(best[1])
        return result

    # ── 表格尾部合并 ─────────────────────────

    @staticmethod
    def _merge_table_footers(text: str) -> str:
        """将 HTML/Markdown 表格后紧跟的短字段行合并到表格末尾

        支持两种表格格式:
            1. HTML:  </table>\\n\\n收款人：蔡翔\\n\\n复核：李晶
            2. Markdown:  | ... |\\n\\n收款人：蔡翔\\n\\n复核：李晶

        合并后字段间用单个 \\n 连接，确保分块时不会被拆散。
        """
        # 模式1: HTML 表格 </table> 后的短字段
        html_pattern = re.compile(
            r'(</table>)\s*\n\s*'
            r'((?:[一-鿿\w]+[：:][^\n]{1,30}\s*\n?\s*)+)',
            re.MULTILINE,
        )
        # 模式2: Markdown 表格行（以 | 开头结尾）后的短字段
        md_pattern = re.compile(
            r'(^\|.+\|\s*$)\s*\n\s*'
            r'((?:[一-鿿\w]+[：:][^\n]{1,30}\s*\n?\s*)+)',
            re.MULTILINE,
        )

        def _merge(m: re.Match) -> str:
            table_end = m.group(1)
            fields = re.sub(r'\n\s*\n', '\n', m.group(2).strip())
            return f'{table_end}\n\n{fields}'

        text = html_pattern.sub(_merge, text)
        text = md_pattern.sub(_merge, text)
        return text

    # ── 各提取方法 ──────────────────────────

    @staticmethod
    def _try_pdfplumber(file_path: str, content: bytes | None = None) -> str:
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
        from pdfminer.high_level import extract_text
        if content:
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
        import pypdf
        if content:
            reader = pypdf.PdfReader(io.BytesIO(content))
        else:
            reader = pypdf.PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _try_llamaindex(self, file_path: str, content: bytes | None = None) -> str:
        try:
            from llama_index.core import SimpleDirectoryReader
            file_dir = os.path.dirname(file_path) or "."
            reader = SimpleDirectoryReader(
                input_dir=file_dir,
                input_files=[file_path],
            )
            documents = reader.load_data()
            return "\n\n".join(doc.text for doc in documents if doc.text)
        except Exception:
            return ""

    @classmethod
    async def _try_ocr(cls, file_path: str, content: bytes | None = None) -> str:
        """PaddleOCR 云服务 OCR 回退（异步非阻塞版）

        使用 httpx.AsyncClient + asyncio.sleep 实现真正的异步轮询，
        OCR 处理期间不会阻塞事件循环，其他 API 请求仍可正常响应。
        """
        import httpx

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

        async with httpx.AsyncClient(timeout=60) as client:
            try:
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

                data = {
                    "model": model,
                    "optionalPayload": json.dumps({
                        "useDocOrientationClassify": False,
                        "useDocUnwarping": False,
                        "useChartRecognition": False,
                    }),
                }

                # 异步提交 OCR 作业
                with open(job_file_path, "rb") as f:
                    files = {"file": (os.path.basename(file_path), f, "application/pdf")}
                    resp = await client.post(api_url, headers=headers, data=data, files=files)

                if resp.status_code != 200:
                    logger.warning("OCR 作业提交失败 (%d): %s", resp.status_code, resp.text[:200])
                    return ""

                job_data = resp.json().get("data", {})
                job_id = job_data.get("jobId", "")
                if not job_id:
                    return ""

                logger.info("OCR 作业已提交: %s", job_id)

                # 异步轮询（不阻塞事件循环！）
                for _ in range(60):
                    await asyncio.sleep(5)
                    r = await client.get(f"{api_url}/{job_id}", headers=headers)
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
                else:
                    logger.warning("OCR 作业超时: %s", job_id)
                    return ""

                if not jsonl_url:
                    return ""

                # 异步下载 OCR 结果
                r = await client.get(jsonl_url, follow_redirects=True)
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
    def _text_to_paragraphs(text: str) -> list[Block]:
        blocks: list[Block] = []
        paras = re.split(r"\n\s*\n", text.strip())
        for para in paras:
            para = para.strip()
            if not para:
                continue
            blocks.append(ParagraphBlock(id=str(uuid.uuid4()), text=para))
        return blocks


# ==================== 解析器注册表 ====================


class ParserRegistry:
    """按文件扩展名分发解析器"""

    def __init__(self):
        self._parsers: dict[str, DocumentParser] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(SimpleDirectoryParser())
        self.register(PDFParser())

    def register(self, parser: DocumentParser) -> None:
        for ext in parser.supported_extensions():
            self._parsers[ext.lower()] = parser

    def get_parser(self, file_path: str) -> DocumentParser | None:
        ext = os.path.splitext(file_path)[1].lower()
        return self._parsers.get(ext)
