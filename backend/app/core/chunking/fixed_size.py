"""固定大小文本分块器 —— 对应 Java 的 FixedSizeTextChunker

按字符数分割文本，可配置重叠。
支持 CJK 感知的边界对齐：优先换行符，然后是句子边界。

Java 来源: core/chunk/strategy/FixedSizeTextChunker.java
"""

from __future__ import annotations

import logging
import re
from typing import Pattern

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategy, VectorChunk

logger = logging.getLogger(__name__)


# CJK 字符范围：一-鿿 为常用区域，还包括
# 㐀-䶿 扩展A区，豈-﫿 兼容区
_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿]")
# 中文句子结束标点
_CN_END = re.compile(r"[。！？：；」』」]")
# 英文句子结束标点（句号/感叹号/问号后跟空格或行尾）
_EN_END = re.compile(r"[.!?](?:\s+|$)")
# URL 延续模式（用于修复跨行的 URL 断裂）
_URL_CHAR = re.compile(r"[a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=]")


class FixedSizeTextChunker(ChunkingStrategy):
    """固定大小文本分块器（对应 Java 的 FixedSizeTextChunker）

    将文本分割为约 chunk_size 字符的块，块之间有 overlap 字符的重叠。
    边界对齐优先级:
        1. 换行符（最高优先级）
        2. 中文句子结束标点
        3. 英文句子结束标点
        4. 字符数限制（兜底）
    """

    def get_mode(self) -> ChunkingMode:
        return ChunkingMode.FIXED_SIZE

    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """执行固定大小分块"""
        if not text or not text.strip():
            return []

        normalized = self._normalize_text(text)
        chunks = self._split_by_chars(normalized, options.chunk_size, options.overlap_size)

        result: list[VectorChunk] = []
        for i, content in enumerate(chunks):
            result.append(VectorChunk(
                index=i,
                content=content,
                embedding_text=content,
                block_type="PARAGRAPH",
            ))

        return result

    # ==================== 内部方法 ====================

    def _split_by_chars(
        self, text: str, chunk_size: int, overlap_size: int
    ) -> list[str]:
        """按字符数分割文本，支持重叠

        边界优先级:
            1. 换行符（在理想边界 ±chunk_size 范围内）
            2. CJK 句子结束（。！？）
            3. 英文句子结束（.!?）
            4. 在 chunk_size 处硬切
        """
        if not text:
            return []
        if chunk_size <= 0:
            return [text]

        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)

            if end >= text_len:
                # 最后一块
                chunks.append(text[start:])
                break

            # 尝试在回溯窗口内找到最佳边界
            boundary = self._adjust_to_boundary(text, start, end)
            chunks.append(text[start:boundary])

            # 计算下一个起始位置（带重叠）
            start = boundary - overlap_size
            if start < 0:
                start = 0

            # 防止死循环：如果边界没推进，强制推进
            if start >= boundary:
                start = boundary

        return chunks

    def _adjust_to_boundary(self, text: str, _start: int, end: int) -> int:
        """按优先级在 end 附近找到最佳分割点

        在 (end - lookback) 到 end 的窗口内查找
        """
        lookback = min(100, end)
        window_start = end - lookback
        window = text[window_start:end]

        # 优先级 1: 换行符（从右往左找，偏向靠后的边界）
        nl_idx = window.rfind("\n")
        if nl_idx != -1:
            return window_start + nl_idx + 1  # 换行符之后

        # 优先级 2: 中文句子结束标点（从右往左）
        cn_matches = list(_CN_END.finditer(window))
        if cn_matches:
            return window_start + cn_matches[-1].end()

        # 优先级 3: 英文句子结束标点（从右往左）
        en_matches = list(_EN_END.finditer(window))
        if en_matches:
            return window_start + en_matches[-1].end()

        # 优先级 4: 硬切
        return end

    @staticmethod
    def _normalize_text(text: str) -> str:
        """规范化文本：修复跨行断裂的 URL、修复 CJK 软换行

        对应 Java 的 FixedSizeTextChunker.normalizeText()
        """
        # 修复：如果 URL 被跨行分割（行尾是 URL 字符且下一行开头也是 URL 字符）
        # 合并看起来是 URL 延续的行
        lines = text.split("\n")
        fixed: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if i + 1 < len(lines):
                next_line = lines[i + 1]
                # 如果行尾是 URL 合法字符且下一行开头也是
                if line and next_line and _URL_CHAR.match(line[-1]) and _URL_CHAR.match(next_line[0]):
                    # 检查：当前行以软换行结束（行尾没有句号等标点）
                    if not line[-1] in ".!?。！？":
                        lines[i + 1] = line + next_line
                        i += 1
                        continue
            fixed.append(line)
            i += 1

        result = "\n".join(fixed)

        # 修复 CJK 软换行：中文 + \n + 中文 → 移除 \n
        result = re.sub(r"(?<=[一-鿿])\n(?=[一-鿿])", "", result)

        return result
