"""结构感知文本分块器 —— 对应 Java 的 StructureAwareTextChunker

基于 Markdown 结构的分块，将文本分割为结构块
（标题、代码围栏、内联原子、段落），然后使用
最小/目标/最大长度约束打包成块。

Java 来源: core/chunk/strategy/StructureAwareTextChunker.java
"""

from __future__ import annotations

import logging
import re
from enum import Enum

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategy, VectorChunk

logger = logging.getLogger(__name__)


class _SegType(str, Enum):
    """内部：结构段类型枚举"""
    HEADING = "HEADING"          # 标题
    CODE_FENCE = "CODE_FENCE"    # 代码围栏
    ATOMIC = "ATOMIC"            # 独立元素（图片、水平线等）
    PARAGRAPH = "PARAGRAPH"      # 段落


class _Segment:
    """单个结构段 —— 对应 Java 的 record Segment"""

    def __init__(self, seg_type: _SegType, text: str, level: int = 0):
        self.type = seg_type      # 段类型
        self.text = text          # 文本内容
        self.level = level        # 标题级别 (1-6) 或 0

    def __repr__(self):
        return f"Segment({self.type.value}, lv={self.level}, len={len(self.text)})"


# 正则表达式
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_CODE_FENCE_RE = re.compile(r"^```", re.MULTILINE)
_ATOMIC_RE = re.compile(r"^!\[.*\]\(.*\)\s*$", re.MULTILINE)  # 图片
_HR_RE = re.compile(r"^[-*_]{3,}\s*$", re.MULTILINE)


class StructureAwareTextChunker(ChunkingStrategy):
    """结构感知文本分块器（对应 Java 的 StructureAwareTextChunker）

    相对于固定大小分块的优势:
    - 只在块边界处分割（从不中断段落）
    - 将代码围栏作为原子单元保留
    - 尊重标题级别的换行
    - 生成语义更连贯的块
    """

    def get_mode(self) -> ChunkingMode:
        return ChunkingMode.STRUCTURE_AWARE

    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """执行结构感知分块"""
        if not text or not text.strip():
            return []

        segments = self._segment_text(text)
        packed = self._pack_segments(segments, options)
        return self._materialize(packed, options)

    # ==================== 分段 ====================

    def _segment_text(self, text: str) -> list[_Segment]:
        """将文本分割为结构段

        逐行扫描识别标题、代码围栏、原子元素、段落。
        对应 Java 的 segmentToBlocks()
        """
        lines = text.split("\n")
        segments: list[_Segment] = []
        i = 0

        while i < len(lines):
            line = lines[i]

            # 代码围栏
            if _CODE_FENCE_RE.match(line):
                fence_text = [line]
                i += 1
                while i < len(lines):
                    fence_text.append(lines[i])
                    if _CODE_FENCE_RE.match(lines[i]):
                        break
                    i += 1
                segments.append(_Segment(_SegType.CODE_FENCE, "\n".join(fence_text)))
                i += 1
                continue

            # 标题
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                segments.append(_Segment(_SegType.HEADING, line, level))
                i += 1
                continue

            # 原子元素（图片、水平线）
            if _ATOMIC_RE.match(line) or _HR_RE.match(line):
                segments.append(_Segment(_SegType.ATOMIC, line))
                i += 1
                continue

            # 空行 —— 段分隔符
            if not line.strip():
                segments.append(_Segment(_SegType.PARAGRAPH, ""))
                i += 1
                continue

            # 段落：收集连续的非空、非特殊行
            para_lines: list[str] = []
            while i < len(lines):
                line = lines[i]
                if (not line.strip()
                        or _HEADING_RE.match(line)
                        or _CODE_FENCE_RE.match(line)
                        or _ATOMIC_RE.match(line)
                        or _HR_RE.match(line)):
                    break
                para_lines.append(line)
                i += 1

            if para_lines:
                segments.append(_Segment(_SegType.PARAGRAPH, "\n".join(para_lines)))

        return segments

    # ==================== 打包 ====================

    def _pack_segments(
        self, segments: list[_Segment], options: ChunkingOptions
    ) -> list[list[_Segment]]:
        """将段按最小/目标/最大长度约束打包成块

        对应 Java 的 packBlocksToChunks()
        """
        target = options.target_chars
        min_chars = options.min_chars
        max_chars = options.max_chars

        chunks: list[list[_Segment]] = []
        current: list[_Segment] = []
        current_len = 0

        for seg in segments:
            seg_len = len(seg.text)

            # 代码围栏和原子元素：如果当前块非空，则强制作为边界
            if seg.type in (_SegType.CODE_FENCE, _SegType.ATOMIC) and current:
                if current_len >= min_chars:
                    chunks.append(current)
                    current = []
                    current_len = 0
                # 如果低于最小值，继续累积

            # 标题：总是作为边界（标题开始新块）
            if seg.type == _SegType.HEADING and current and current_len >= min_chars:
                chunks.append(current)
                current = []
                current_len = 0

            # 如果加上此段会超过 max_chars 且有内容，则丢弃
            if current and current_len + seg_len > max_chars:
                chunks.append(current)
                current = []
                current_len = 0

            # 如果段本身超过 max_chars，内部拆分
            if seg_len > max_chars and seg.type in (_SegType.PARAGRAPH,):
                # 先丢弃当前块
                if current:
                    chunks.append(current)
                    current = []
                    current_len = 0
                # 拆成更小的块
                for sub_seg in self._split_long_segment(seg, max_chars):
                    chunks.append([sub_seg])
                continue

            current.append(seg)
            current_len += seg_len

        if current:
            chunks.append(current)

        # 如果有块低于 min_chars，尽可能与下一个合并
        merged: list[list[_Segment]] = []
        for chunk in chunks:
            chunk_len = sum(len(s.text) for s in chunk)

            if merged and chunk_len < min_chars and merged[-1]:
                last_chunk = merged[-1]
                last_len = sum(len(s.text) for s in last_chunk)
                if last_len + chunk_len <= max_chars:
                    last_chunk.extend(chunk)
                    continue

            merged.append(chunk)

        return merged

    def _split_long_segment(
        self, seg: _Segment, max_chars: int
    ) -> list[_Segment]:
        """拆分过长的段落段"""
        text = seg.text
        parts: list[str] = []

        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))

            if end >= len(text):
                parts.append(text[start:])
                break

            # 尝试在换行符处对齐
            nl = text.rfind("\n", start, end)
            if nl > start:
                end = nl + 1
            else:
                # 尝试句子边界
                for pattern in [r"[。！？]", r"[.!?]\s"]:
                    m = list(re.finditer(pattern, text[start:end]))
                    if m:
                        end = start + m[-1].end()
                        break

            parts.append(text[start:end])
            start = end

        return [_Segment(seg.type, p, seg.level) for p in parts]

    # ==================== 物化 ====================

    def _materialize(
        self, packed: list[list[_Segment]], options: ChunkingOptions
    ) -> list[VectorChunk]:
        """将打包后的段转为 VectorChunk 列表

        对应 Java 的 materialize()，支持可选的重叠
        """
        chunks: list[VectorChunk] = []

        for i, segs in enumerate(packed):
            content = "\n".join(s.text for s in segs if s.text.strip())
            if not content.strip():
                continue

            chunks.append(VectorChunk(
                index=i,
                content=content,
                embedding_text=content,
                block_type="STRUCTURE_AWARE",
            ))

        return chunks
