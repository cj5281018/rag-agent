"""Block-Aware 智能分块

这是最复杂的分块策略。它将每种 Block 类型分发到专门的块处理器，
然后贪婪地将相邻的小块打包在一起。
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

from app.models.chunk import (
    Block, BlockType,
    CodeBlock, HeadingBlock, ImageBlock, ListBlock,
    ParagraphBlock, TableBlock, VectorChunk,
)

logger = logging.getLogger(__name__)


# ==================== 配置 ====================


@dataclass
class BlockChunkConfig:
    """Block-Aware 分块配置"""
    max_chars: int = 512                        # 每块最大字符数
    overlap_chars: int = 50                     # 重叠字符数
    rows_per_chunk: int = 10                    # 每块表格行数
    max_list_items: int = 15                    # 列表最大项数
    list_items_per_chunk: int = 10              # 每块列表项数
    min_chunk_chars: int = 80                   # 低于此值的小块触发强制合并（语言无关）


# ==================== 标题上下文管理 ====================


class HeadingHandler:
    """标题处理器，维护块的大纲路径上下文"""

    def __init__(self):
        self._path: list[str] = []              # 当前大纲路径
        self._last_heading: str = ""            # 最后一个标题文本

    def update(self, heading_block: HeadingBlock) -> None:
        """根据标题级别更新大纲路径

        如果级别 > len(path)，则追加；否则截断再追加
        """
        level = heading_block.level
        text = heading_block.text.strip()

        # 将路径截断到 (level - 1)
        self._path = self._path[: level - 1]

        # 追加此标题（如有需要则填充间隙）
        while len(self._path) < level:
            self._path.append(text)

        self._last_heading = text

    @property
    def path(self) -> list[str]:
        """获取当前大纲路径"""
        return list(self._path)

    def section_context(self) -> str:
        """当前章节的上下文字符串（例如 '安装 > 快速开始'）"""
        return " > ".join(p for p in self._path if p)


# ==================== 块上下文（分发器间的状态） ====================


@dataclass
class ChunkContext:
    """块上下文，在分发器中传递的可变状态

    跟踪索引计数、累积内容、大纲路径等
    """
    index: int = 0                                           # 当前块索引
    outline_path: list[str] = field(default_factory=list)    # 大纲路径
    section_context: str = ""                                # 章节上下文

    def next_index(self) -> int:
        """获取下一个块索引并自增"""
        idx = self.index
        self.index += 1
        return idx

    def update_from_heading(self, handler: HeadingHandler) -> None:
        """从标题处理器更新上下文"""
        self.outline_path = list(handler.path)
        self.section_context = handler.section_context()


# ==================== 块打包器（后处理器） ====================


class ChunkPacker:
    """块打包器

    将相邻的小文本块合并到 max_chars 以内，并添加块级重叠以保持上下文连贯
    """

    def __init__(self, config: BlockChunkConfig):
        self._config = config

    def pack(self, chunks: list[VectorChunk]) -> list[VectorChunk]:
        """贪婪合并相邻小块，然后添加重叠尾部"""
        if not chunks:
            return []

        # 阶段 1: 合并相邻小块
        merged = self._merge_small(chunks)

        # 阶段 2: 添加重叠尾部
        merged = self._add_overlap_tails(merged)

        # 重新索引
        for i, c in enumerate(merged):
            c.index = i

        return merged

    def _merge_small(self, chunks: list[VectorChunk]) -> list[VectorChunk]:
        """贪婪合并相邻小块

        两阶段策略：
          阶段 1 — 正常合并：同类型文本块（PARAGRAPH/HEADING/STRUCTURE_AWARE）且不超 max_chars
          阶段 2 — 强制合并：当前块 ≤ min_chunk_chars 时，无视类型限制强制并入前驱
          阶段 3 — 反向合并：前驱块 ≤ min_chunk_chars 时，反向并入当前块

        这是 LangChain _merge_splits / Unstructured combine_text_under_n_chars 等
        成熟方案的通用做法：纯尺寸驱动，零硬编码，语言无关。
        """
        if not chunks:
            return []

        result: list[VectorChunk] = [copy.deepcopy(chunks[0])]
        max_chars = self._config.max_chars
        min_chars = self._config.min_chunk_chars

        for chunk in chunks[1:]:
            last = result[-1]

            combined_len = len(last.content) + len(chunk.content)

            # ── 阶段 1: 正常合并（同类型文本块 + 不超限） ──
            if (last.block_type in ("PARAGRAPH", "HEADING", "STRUCTURE_AWARE")
                    and chunk.block_type in ("PARAGRAPH", "HEADING", "STRUCTURE_AWARE")
                    and combined_len <= max_chars):
                self._merge_into_last(last, chunk)
                continue

            # ── 阶段 2: 当前块是小碎片 → 强制并入前驱（不限前驱类型） ──
            if self._is_small_fragment(chunk, min_chars):
                self._merge_into_last(last, chunk)
                continue

            # ── 阶段 3: 前驱块是小碎片 → 反向并入当前块 ──
            if self._is_small_fragment(last, min_chars):
                self._merge_reverse(last, chunk)
                result[-1] = chunk  # 替换为合并后的 chunk
                continue

            result.append(copy.deepcopy(chunk))

        return result

    # ── 合并辅助方法 ──

    @staticmethod
    def _merge_into_last(last: VectorChunk, chunk: VectorChunk) -> None:
        """将 chunk 合并到 last 中（向前合并）"""
        if last.content:
            last.content += "\n" + chunk.content
        else:
            last.content = chunk.content
        last.embedding_text = last.content
        last.source_block_ids.extend(chunk.source_block_ids)
        # 采用后一块的大纲路径（通常更具体）
        if chunk.outline_path:
            last.outline_path = chunk.outline_path
            last.section_context = chunk.section_context

    @staticmethod
    def _merge_reverse(small: VectorChunk, target: VectorChunk) -> None:
        """将 small 反向合并到 target 中（small 的内容前置到 target 前面）"""
        if target.content:
            target.content = small.content + "\n" + target.content
        else:
            target.content = small.content
        target.embedding_text = target.content
        target.source_block_ids = small.source_block_ids + target.source_block_ids

    @staticmethod
    def _is_small_fragment(chunk: VectorChunk, min_chars: int = 80) -> bool:
        """检测是否为应被强制合并的小碎片

        通用判断：块内容 ≤ min_chars，且不是独立结构块。
        语言无关，适用于任何文档格式（中文发票、英文 invoice、纯数字表单等）。
        """
        if chunk.block_type in ("HEADING", "CODE", "IMAGE"):
            return False
        return len(chunk.content.strip()) <= min_chars

    def _add_overlap_tails(self, chunks: list[VectorChunk]) -> list[VectorChunk]:
        """添加上一块的尾部重叠以保持上下文连贯

        对于每个块（第一个除外），在前面加上前一块的尾部
        """
        if len(chunks) <= 1:
            return chunks

        overlap = self._config.overlap_chars
        if overlap <= 0:
            return chunks

        result: list[VectorChunk] = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = copy.deepcopy(chunks[i])

            # 取前一块的最后 overlap 个字符
            if len(prev.content) > overlap:
                tail = prev.content[-overlap:]
            else:
                tail = prev.content

            # 只有当尾部不与当前块开头重复时才添加
            if tail and not curr.content.startswith(tail):
                curr.content = tail + "\n...\n" + curr.content

            result.append(curr)

        return result


# ==================== 各类型块的分块器 ====================


class ParagraphChunker:
    """段落分块器"""

    def __init__(self, config: BlockChunkConfig):
        self._config = config

    def chunk(self, block: ParagraphBlock, ctx: ChunkContext) -> list[VectorChunk]:
        """将段落分块"""
        text = block.text
        if not text.strip():
            return []

        max_chars = self._config.max_chars
        overlap = self._config.overlap_chars

        if len(text) <= max_chars:
            return [self._make_chunk(text, text, ctx, block, "PARAGRAPH")]

        # 拆分长段落
        chunks: list[VectorChunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + max_chars, len(text))

            if end < len(text):
                # 尝试在句子边界对齐
                lookback = min(200, end - start)
                search_start = end - lookback
                window = text[search_start:end]

                for sep in ["\n", "。", "！", "？", ".\n", "! ", "? "]:
                    pos = window.rfind(sep)
                    if pos != -1:
                        end = search_start + pos + len(sep)
                        break

            chunk_text = text[start:end]
            embed_text = self._build_embedding_text(chunk_text)
            chunks.append(self._make_chunk(chunk_text, embed_text, ctx, block, "PARAGRAPH", idx))
            idx += 1

            next_start = end - overlap
            if next_start <= start:
                next_start = end
            start = next_start
            if start >= len(text):
                break

        return chunks

    @staticmethod
    def _build_embedding_text(text: str) -> str:
        """清理文本用于嵌入"""
        return text.strip()

    @staticmethod
    def _make_chunk(
        content: str, embed_text: str, ctx: ChunkContext,
        block: Block, block_type: str, index: int = 0,
    ) -> VectorChunk:
        """创建向量块"""
        return VectorChunk(
            index=ctx.next_index() if index == 0 else index,
            content=content,
            embedding_text=embed_text,
            block_type=block_type,
            source_block_ids=[block.id],
            outline_path=list(ctx.outline_path),
            section_context=ctx.section_context,
        )


class TableChunker:
    """表格分块器

    将表格转为键值文本表示用于嵌入。
    按行数拆分大表格。
    """

    def __init__(self, config: BlockChunkConfig):
        self._config = config

    def chunk(self, block: TableBlock, ctx: ChunkContext) -> list[VectorChunk]:
        """将表格分块"""
        if not block.headers and not block.rows:
            return []

        rows_per_chunk = self._config.rows_per_chunk
        chunks: list[VectorChunk] = []

        has_caption = bool(block.caption_text)
        caption = block.caption_text or ""

        for chunk_idx, row_batch in enumerate(
            [block.rows[i:i + rows_per_chunk] for i in range(0, max(len(block.rows), 1), rows_per_chunk)]
        ):
            # 构建渲染文本（Markdown 表格）
            md = self._render_markdown(block.headers, row_batch, caption, chunk_idx)
            # 构建嵌入文本（键值对）
            embed = self._build_embedding_text(block.headers, row_batch, caption, chunk_idx)

            chunks.append(VectorChunk(
                index=ctx.next_index(),
                content=md,
                embedding_text=embed,
                block_type="TABLE",
                source_block_ids=[block.id],
                outline_path=list(ctx.outline_path),
                section_context=ctx.section_context,
            ))

        return chunks

    def _render_markdown(
        self, headers: list[str], rows: list[list[str]],
        caption: str, chunk_idx: int,
    ) -> str:
        """将表格渲染为 Markdown 格式"""
        lines: list[str] = []
        if caption and chunk_idx == 0:
            lines.append(f"<!-- {caption} -->")
        if headers:
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            # 如果行比表头短则补齐
            padded = list(row) + [""] * (len(headers) - len(row))
            lines.append("| " + " | ".join(padded[:len(headers)]) + " |")
        return "\n".join(lines)

    def _build_embedding_text(
        self, headers: list[str], rows: list[list[str]],
        caption: str, chunk_idx: int,
    ) -> str:
        """构建用于嵌入的键值表示"""
        parts: list[str] = []
        if caption and chunk_idx == 0:
            parts.append(f"table: {caption}")
        for row in rows:
            pairs: list[str] = []
            for i, val in enumerate(row):
                key = headers[i] if i < len(headers) else f"col_{i}"
                if val.strip():
                    pairs.append(f"{key}: {val.strip()}")
            if pairs:
                parts.append(" | ".join(pairs))
        return "\n".join(parts)


class CodeChunker:
    """代码分块器，将代码块作为原子单元保留"""

    def chunk(self, block: CodeBlock, ctx: ChunkContext) -> list[VectorChunk]:
        """将代码块分块（整体作为一块）"""
        if not block.code.strip():
            return []

        lang = block.language or ""
        content = f"```{lang}\n{block.code}\n```"

        return [VectorChunk(
            index=ctx.next_index(),
            content=content,
            embedding_text=block.code,
            block_type="CODE",
            source_block_ids=[block.id],
            outline_path=list(ctx.outline_path),
            section_context=ctx.section_context,
        )]


class ListChunker:
    """列表分块器，保留列表结构

    将长列表拆分为多个块，每个块注入标题上下文
    """

    def __init__(self, config: BlockChunkConfig):
        self._config = config

    def chunk(self, block: ListBlock, ctx: ChunkContext) -> list[VectorChunk]:
        """将列表分块"""
        if not block.items:
            return []

        items_per_chunk = self._config.list_items_per_chunk
        chunks: list[VectorChunk] = []

        for chunk_idx in range(0, len(block.items), items_per_chunk):
            batch = block.items[chunk_idx:chunk_idx + items_per_chunk]
            prefix = "- " if not block.ordered else f"{chunk_idx + 1}. "
            content_items: list[str] = []

            for item in batch:
                if ctx.outline_path:
                    content_items.append(f"[{ctx.section_context}] {prefix}{item}")
                else:
                    content_items.append(f"{prefix}{item}")

            content = "\n".join(content_items)
            chunks.append(VectorChunk(
                index=ctx.next_index(),
                content=content,
                embedding_text=content,
                block_type="LIST",
                source_block_ids=[block.id],
                outline_path=list(ctx.outline_path),
                section_context=ctx.section_context,
            ))

        return chunks


class ImageChunker:
    """图片分块器，保留图片引用

    简化版：没有 VLM 描述。
    仅创建包含标题/alt 文本的块
    """

    def chunk(self, block: ImageBlock, ctx: ChunkContext) -> list[VectorChunk]:
        """将图片分块"""
        caption = block.caption or ""
        desc = block.asset_ref.description if block.asset_ref else ""
        alt = desc or caption or "[Image]"

        return [VectorChunk(
            index=ctx.next_index(),
            content=f"![{alt}]" + (f"({block.asset_ref.url})" if block.asset_ref and block.asset_ref.url else ""),
            embedding_text=alt,
            block_type="IMAGE",
            source_block_ids=[block.id],
            outline_path=list(ctx.outline_path),
            section_context=ctx.section_context,
        )]


# ==================== 分发器 ====================


class BlockAwareChunkerDispatcher:
    """Block-Aware 智能分块分发器

    将每个 Block 分发到对应的类型化分块器，然后打包结果
    """

    def __init__(self, config: BlockChunkConfig):
        """初始化分发器"""
        self._config = config
        self._heading_handler = HeadingHandler()
        self._paragraph_chunker = ParagraphChunker(config)
        self._table_chunker = TableChunker(config)
        self._code_chunker = CodeChunker()
        self._list_chunker = ListChunker(config)
        self._image_chunker = ImageChunker()
        self._packer = ChunkPacker(config)

    def dispatch(self, blocks: list[Block]) -> list[VectorChunk]:
        """主入口：分发块并打包结果"""
        if not blocks:
            return []

        ctx = ChunkContext()
        all_chunks: list[VectorChunk] = []

        for block in blocks:
            # 更新标题处理器
            if block.block_type == BlockType.HEADING and isinstance(block, HeadingBlock):
                self._heading_handler.update(block)
                ctx.update_from_heading(self._heading_handler)

            # 按类型分发
            chunks = self._dispatch_block(block, ctx)
            all_chunks.extend(chunks)

        # 打包（合并小块 + 重叠尾部）
        result = self._packer.pack(all_chunks)
        return result

    def _dispatch_block(self, block: Block, ctx: ChunkContext) -> list[VectorChunk]:
        """将块路由到对应的分块器"""
        if block.block_type == BlockType.PARAGRAPH and isinstance(block, ParagraphBlock):
            return self._paragraph_chunker.chunk(block, ctx)
        elif block.block_type == BlockType.TABLE and isinstance(block, TableBlock):
            return self._table_chunker.chunk(block, ctx)
        elif block.block_type == BlockType.CODE and isinstance(block, CodeBlock):
            return self._code_chunker.chunk(block, ctx)
        elif block.block_type == BlockType.LIST and isinstance(block, ListBlock):
            return self._list_chunker.chunk(block, ctx)
        elif block.block_type == BlockType.IMAGE and isinstance(block, ImageBlock):
            return self._image_chunker.chunk(block, ctx)
        elif block.block_type == BlockType.HEADING:
            # 标题用于更新上下文，但也会创建一个小块
            if isinstance(block, HeadingBlock) and block.text.strip():
                return [VectorChunk(
                    index=ctx.next_index(),
                    content=block.text,
                    embedding_text=block.text,
                    block_type="HEADING",
                    source_block_ids=[block.id],
                    outline_path=list(ctx.outline_path),
                    section_context=ctx.section_context,
                )]
        return []
