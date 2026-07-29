"""语义递归分块策略（Semantic Recursive Chunking）

Datawhale All-in-RAG 参考实现：
  - 递归字符分块（RecursiveCharacterTextSplitter）作为核心切分算法
  - 按标题/段落边界检测章节，保证每个 chunk 的 section_id 一致
  - 每个 chunk 携带 section_id 和 chunk_order，用于检索时 Section 扩展

设计思路：
  第一层：按标题/段落边界检测章节（"摘要"、"方法"、"实验"等）
  第二层：章节内用递归字符分块，分隔符优先级从高到低
  第三层：建立关联，每个 chunk 存储 section_id + chunk_order
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from app.core.chunking.base import ChunkingStrategy, ChunkingMode
from app.models.chunk import ChunkingOptions, VectorChunk

logger = logging.getLogger(__name__)

# 递归分块的分隔符优先级（从高到低）
# 优先用段落边界，逐步降到字符级
SEPARATORS = ["\n\n", "\n", "。", "；", "，", " ", ""]

# 常见章节标题关键词（中英文）
SECTION_HEADINGS = [
    "摘要", "abstract",
    "引言", "绪论", "introduction",
    "相关工作", "related work",
    "方法", "算法", "method", "approach", "algorithm",
    "实验", "试验", "experiment", "evaluation",
    "结果", "讨论", "result", "discussion",
    "结论", "总结", "conclusion",
    "参考文献", "reference",
]


class SemanticRecursiveChunker(ChunkingStrategy):
    """语义递归分块器

    Datawhale All-in-RAG 参考实现：
      - 第一层：按章节边界切分（标题检测 + 段落边界兜底）
      - 第二层：章节内递归字符分块（中文感知分隔符）
      - 第三层：建立关联（section_id, chunk_order, prev/next window）

    对比旧的 structure_aware（固定 1400 chars），本策略：
      - 保证每个 chunk 内主题一致（按章节切分）
      - chunk 间有关联信息（section_id），检索时可扩展
      - 中英文分隔符友好（。；，等）
    """

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        min_chunk_chars: int = 100,
    ):
        """初始化

        Args:
            chunk_size: 每个子块的目标字符数
            overlap: 块间重叠字符数
            min_chunk_chars: 低于此值合并到前一块
        """
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._min_chunk_chars = min_chunk_chars

    def get_mode(self) -> ChunkingMode:
        """返回模式标识（ChunkingStrategy 接口）"""
        return ChunkingMode.SEMANTIC_RECURSIVE

    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """实现 ChunkingStrategy 接口

        两步分块：
          1. 按章节边界切分（标题检测）
          2. 章节内递归字符分块 + 建立关联

        Args:
            text: 原始文档文本
            options: 分块选项（chunk_size, overlap 等）

        Returns:
            VectorChunk 列表（基础字段已设置，kb_name/doc_id 等由 pipeline 填充）
        """
        if not text.strip():
            return []

        # 从 options 中提取参数
        cfg = options.to_config_map()
        chunk_size = cfg.get("chunkSize") or self._chunk_size

        # ── 第一层：按章节边界切分 ──
        sections = self._split_into_sections(text)

        # ── 第二层：每个章节内递归分块 ──
        all_chunks: list[VectorChunk] = []
        for section_name, section_text in sections:
            sub_chunks = self._split_section(
                text=section_text,
                section_name=section_name,
                chunk_size=chunk_size,
            )
            all_chunks.extend(sub_chunks)

        # ── 第三层：建立前后窗口关联 ──
        for i, chunk in enumerate(all_chunks):
            if i > 0:
                chunk.prev_window = all_chunks[i - 1].content
            if i < len(all_chunks) - 1:
                chunk.next_window = all_chunks[i + 1].content

        logger.info(
            "语义递归分块完成: %d 个章节, %d 个分块",
            len(sections), len(all_chunks),
        )
        return all_chunks

    # ── 第一层：章节检测 ──────────────────────────

    def _split_into_sections(
        self, text: str,
    ) -> list[tuple[str, str]]:
        """按章节边界将文档切分为语义段落

        检测优先级：
          1. 标题行（## 方法、### 3.1 等）
          2. 章节关键词匹配（"方法"、"实验"等）
          3. 段落边界兜底（连续两个以上换行）

        Returns:
            [(section_name, section_text), ...]
            章节名为空字符串表示"未识别章节"
        """
        lines = text.split("\n")
        sections: list[tuple[str, str]] = []
        current_section = ""
        current_lines: list[str] = []

        for line in lines:
            heading = self._detect_heading(line)
            if heading is not None:
                # 保存上一章节
                if current_lines:
                    sections.append((current_section, "\n".join(current_lines).strip()))
                current_section = heading
                current_lines = [line]
            else:
                current_lines.append(line)

        # 最后一章
        if current_lines:
            sections.append((current_section, "\n".join(current_lines).strip()))

        return sections

    def _detect_heading(self, line: str) -> str | None:
        """检测一行是否为章节标题

        支持格式：
          - Markdown: ## 方法、### 3.1 实验设置
          - 纯文本:   "3. 方法"、"3.1 实验结果"
          - 中文:     "方法"、"实验结果"
        """
        text = line.strip()
        if not text:
            return None

        # Markdown 标题（# 开头）
        md_match = re.match(r"^#{1,6}\s+(.+)$", text)
        if md_match:
            return md_match.group(1).strip()

        # 编号标题： "3. 方法" 或 "3.1 实验结果"
        num_match = re.match(
            r"^(?:第[一二三四五六七八九十]+章|[0-9]+(?:\.[0-9]+)*)\s*[.、．\s]*(.+)$",
            text,
        )
        if num_match:
            return num_match.group(1).strip()

        # 纯文本标题：匹配常见章节关键词
        for kw in SECTION_HEADINGS:
            if kw in text.lower():
                return text

        return None

    # ── 第二层：递归分块 ──────────────────────────

    def _split_section(
        self,
        text: str,
        section_name: str,
        chunk_size: int,
    ) -> list[VectorChunk]:
        """将单个章节的内容递归切分为子块

        使用递归字符分块算法，从高优先级分隔符开始尝试。
        每个子块携带 section_id + chunk_order。
        """
        if not text.strip():
            return []

        # 递归分块
        segments = self._recursive_split(text, chunk_size, SEPARATORS, 0)

        # 合并过短片段
        segments = self._merge_short(segments)

        # 生成 VectorChunk
        chunks: list[VectorChunk] = []
        for i, seg in enumerate(segments):
            chunk = VectorChunk(
                chunk_id=str(uuid.uuid4()),
                index=i,
                content=seg,
                embedding_text=seg,
                block_type="PARAGRAPH",
                section_id=section_name,
                chunk_order=i,
            )
            chunks.append(chunk)

        return chunks

    def _recursive_split(
        self,
        text: str,
        chunk_size: int,
        separators: list[str],
        depth: int,
    ) -> list[str]:
        """递归字符分块

        从高优先级分隔符开始，如果切分后每个片段 ≤ chunk_size 则返回；
        否则对超长片段递归使用下一级分隔符。

        Args:
            text: 待切分文本
            chunk_size: 目标块大小
            separators: 分隔符优先级列表
            depth: 递归深度

        Returns:
            切分后的文本片段列表
        """
        if len(text) <= chunk_size or depth >= len(separators):
            return [text]

        sep = separators[depth]
        if sep == "":
            # 字符级：强制按 chunk_size 截断
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        if sep not in text:
            # 当前分隔符不存在，尝试更细粒度的
            return self._recursive_split(text, chunk_size, separators, depth + 1)

        # 用当前分隔符切分
        raw_parts = text.split(sep)
        parts = [p.strip() for p in raw_parts if p.strip()]

        # 合并到接近 chunk_size
        merged = self._merge_to_fit(parts, chunk_size)

        # 如果有片段仍超长，递归处理
        result: list[str] = []
        for m in merged:
            if len(m) > chunk_size:
                result.extend(
                    self._recursive_split(m, chunk_size, separators, depth + 1)
                )
            else:
                result.append(m)

        return result

    # ── 合并辅助 ──────────────────────────

    def _merge_to_fit(self, parts: list[str], chunk_size: int) -> list[str]:
        """将切分后的片段合并到接近 chunk_size

        贪心合并：从前往后累加，直到超过 chunk_size 则新起一块。
        """
        if not parts:
            return []

        merged: list[str] = []
        current = parts[0]

        for p in parts[1:]:
            sep_guess = "\n" if len(current) > 50 else " "
            if len(current) + len(sep_guess) + len(p) <= chunk_size:
                current += sep_guess + p
            else:
                merged.append(current)
                current = p
        merged.append(current)

        return merged

    def _merge_short(self, segments: list[str]) -> list[str]:
        """将过短的片段合并到前一段"""
        if not segments:
            return []

        merged: list[str] = []
        for seg in segments:
            if not merged:
                merged.append(seg)
            elif len(seg) < self._min_chunk_chars:
                merged[-1] += "\n" + seg
            else:
                merged.append(seg)
        return merged
