"""句子窗口分块策略（Sentence Window Chunking）

用于 Phase 2：句子窗口检索。

原理：
  索引阶段：文档切成短句/短段落（~256 chars）→ 向量化
            每个短段的 metadata 存储其前后 N 段的文本（window_size=3~5）

  检索阶段：用短段做相似度搜索 → 精度高 → 命中核心句子
            后处理：用 window 文本替换检索到的孤立段落 → 上下文完整

  生成阶段：LLM 拿到的是带完整上下文的段落，而非碎片

适用场景：
  - 论文方法部分查询、"细节描述"类问题
  - 现有 chunk 策略导致信息碎片化的知识库
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from app.models.chunk import VectorChunk

logger = logging.getLogger(__name__)


class SentenceWindowChunker:
    """句子窗口分块器

    将文档切分为短句/短段落，并为每个块附加前后窗口文本。
    窗口文本存储在 VectorChunk.prev_window / next_window 字段中，
    检索后由 SentenceWindowPostProcessor 替换使用。
    """

    def __init__(
        self,
        chunk_size: int = 256,       # 每段最大字符数
        window_size: int = 3,        # 前后各取 N 段作为窗口
        min_chunk_chars: int = 30,   # 低于此值的小段会被合并到前一段
    ):
        self._chunk_size = chunk_size
        self._window_size = window_size
        self._min_chunk_chars = min_chunk_chars

    def chunk(
        self,
        text: str,
        kb_name: str = "",
        doc_id: str = "",
        doc_title: str = "",
        doc_authors: str = "",
        doc_year: str = "",
        section_context: str = "",
    ) -> list[VectorChunk]:
        """将文本切分为句子窗口块

        步骤：
          1. 按段落/句子边界切分文本（双换行、句号、问号等）
          2. 合并过短的片段（低于 min_chunk_chars）
          3. 为每个块附加前后窗口文本

        Args:
            text: 原始文档文本
            kb_name: 知识库名称
            doc_id: 文档 ID
            doc_title: 文档标题
            doc_authors: 文档作者
            doc_year: 文档年份
            section_context: 章节上下文

        Returns:
            VectorChunk 列表，每个 chunk 含 prev_window/next_window
        """
        if not text.strip():
            return []

        # ── 1. 按句子/段落边界切分 ──
        raw_segments = self._split_into_segments(text)

        # ── 2. 合并过短片段 ──
        segments = self._merge_short_segments(raw_segments)

        if not segments:
            return []

        # ── 3. 构建窗口并生成 VectorChunk ──
        chunks: list[VectorChunk] = []
        for i, seg in enumerate(segments):
            # 计算前后窗口
            prev_window = self._build_window(segments, i, self._window_size, backward=True)
            next_window = self._build_window(segments, i, self._window_size, backward=False)

            chunk = VectorChunk(
                chunk_id=str(uuid.uuid4()),
                index=i,
                content=seg,
                embedding_text=seg,
                block_type="PARAGRAPH",
                kb_name=kb_name,
                doc_id=doc_id,
                section_context=section_context,
                prev_window=prev_window,
                next_window=next_window,
                doc_title=doc_title,
                doc_authors=doc_authors,
                doc_year=doc_year,
            )
            chunks.append(chunk)

        logger.debug("句子窗口分块: %d 段 (%d 字符)", len(chunks), len(text))
        return chunks

    # ── 切分逻辑 ──────────────────────────

    def _split_into_segments(self, text: str) -> list[str]:
        """将文本按句子/段落边界切分

        切分优先级：
          1. 段落边界（连续两个以上换行）
          2. 句子边界（句号、问号、感叹号 + 换行/空格）
          3. 长度超过 chunk_size 时强制截断
        """
        # 先按段落边界切分
        paragraphs = re.split(r"\n\s*\n", text.strip())
        segments: list[str] = []

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 如果段落超过 chunk_size，按句子进一步切分
            if len(para) > self._chunk_size:
                sentences = self._split_sentences(para)
                for sent in sentences:
                    sent = sent.strip()
                    if sent:
                        # 如果句子仍然超过 chunk_size，强制截断
                        while len(sent) > self._chunk_size:
                            segments.append(sent[:self._chunk_size])
                            sent = sent[self._chunk_size:]
                        if sent:
                            segments.append(sent)
            else:
                segments.append(para)

        return segments

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """按句子边界切分文本

        支持中英文句号、问号、感叹号、分号。
        保留标点符号在句尾。
        """
        # 匹配句子结束标志：中英文句号、问号、感叹号、分号 + 空格/换行
        parts = re.split(r"(?<=[。！？\.\!\?\;\n])\s*", text)
        return [p.strip() for p in parts if p.strip()]

    def _merge_short_segments(self, segments: list[str]) -> list[str]:
        """合并过短的片段到前一个片段中

        低于 min_chunk_chars 的段落会被合并到前一段，
        确保每个 chunk 都有足够的语义信息。
        """
        if not segments:
            return []

        merged: list[str] = []
        for seg in segments:
            if not merged:
                merged.append(seg)
            elif len(seg) < self._min_chunk_chars:
                # 过短：合并到前一段
                merged[-1] += "\n" + seg
            else:
                merged.append(seg)

        return merged

    # ── 窗口构建 ──────────────────────────

    @staticmethod
    def _build_window(
        segments: list[str],
        current_idx: int,
        window_size: int,
        backward: bool = True,
    ) -> str:
        """构建当前段的窗口文本（前 window_size 段或后 window_size 段）

        Args:
            segments: 全部分段列表
            current_idx: 当前段索引
            window_size: 窗口大小
            backward: True=向前取 N 段，False=向后取 N 段

        Returns:
            拼接后的窗口文本，各段之间用双换行分隔
        """
        if backward:
            start = max(0, current_idx - window_size)
            end = current_idx
        else:
            start = current_idx + 1
            end = min(len(segments), current_idx + 1 + window_size)

        if start >= end:
            return ""

        return "\n\n".join(segments[start:end])
