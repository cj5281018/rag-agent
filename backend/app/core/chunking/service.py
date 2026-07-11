"""结构化分块服务 —— 对应 Java 的 StructuredChunkingService

Block-Aware 分块和传统分块（固定大小/结构感知）的统一入口。
决策逻辑:
    1. blocks 非空 → BlockAwareDispatcher
    2. blocks 为空 → ChunkingStrategy（按模式）
    3. chunk_size == -1 → 整份文档（单块）
"""

from __future__ import annotations

import logging
from typing import Any

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategyFactory
from app.core.chunking.block_aware import BlockAwareChunkerDispatcher, BlockChunkConfig
from app.models.chunk import Block, VectorChunk

logger = logging.getLogger(__name__)


class StructuredChunkingService:
    """结构化分块服务 —— 对应 Java 的 StructuredChunkingService

    系统中所有分块的单例决策入口。
    同时用于摄取管道和直接知识文档处理。
    """

    WHOLE_DOC_SENTINEL = -1          # 整份文档的哨兵值
    DEFAULT_MAX_CHARS = 512          # 默认最大字符数
    DEFAULT_OVERLAP = 64             # 默认重叠字符数

    def __init__(
        self,
        strategy_factory: ChunkingStrategyFactory,
        block_aware_dispatcher: BlockAwareChunkerDispatcher | None = None,
    ):
        """初始化分块服务"""
        self._factory = strategy_factory
        self._block_dispatcher = block_aware_dispatcher

    def chunk(
        self,
        blocks: list[Block] | None,
        fallback_text: str,
        mode: ChunkingMode,
        options: ChunkingOptions | None = None,
        rows_per_chunk: int | None = None,
    ) -> list[VectorChunk]:
        """统一分块入口 —— 对应 Java 的 StructuredChunkingService.chunk()

        参数:
            blocks: 解析后的文档块（可能为空）
            fallback_text: 块为空时的原始文本回退
            mode: 传统分块模式（仅当块为空时使用）
            options: 分块选项（大小、重叠等）
            rows_per_chunk: Block-Aware 分块的表格行限制

        返回:
            VectorChunk 列表（尚未嵌入）
        """
        opts = options or ChunkingOptions()

        # 哨兵：整份文档作为单块
        if self._is_whole_document(opts):
            return self._whole_document_chunk(blocks, fallback_text)

        # Block-Aware 路径
        if blocks:
            config = self._to_block_chunk_config(opts, rows_per_chunk)
            if self._block_dispatcher:
                return self._block_dispatcher.dispatch(blocks)
            else:
                logger.warning("Block-Aware 分发器未配置，回退到传统分块")

        # 传统文本分块路径
        text = fallback_text or ""
        if not text.strip():
            return []

        strategy = self._factory.get(mode)
        if not strategy:
            logger.warning("模式 %s 没有对应的策略，回退到固定大小分块", mode)
            strategy = self._factory.get(ChunkingMode.FIXED_SIZE)
        if not strategy:
            raise ValueError("没有可用的分块策略")

        return strategy.chunk(text, opts)

    # ==================== 辅助方法 ====================

    @staticmethod
    def _is_whole_document(options: ChunkingOptions) -> bool:
        """检查是否整份文档模式"""
        cfg = options.to_config_map()
        for key in ("chunkSize", "targetChars"):
            if cfg.get(key) == StructuredChunkingService.WHOLE_DOC_SENTINEL:
                return True
        return False

    def _whole_document_chunk(
        self, blocks: list[Block] | None, fallback_text: str,
    ) -> list[VectorChunk]:
        """将整份文档作为单块"""
        content = fallback_text or ""
        if not content and blocks:
            from app.core.chunking.block_aware import HeadingHandler
            # 将块渲染为文本
            parts: list[str] = []
            for block in blocks:
                from app.models.chunk import (
                    ParagraphBlock, HeadingBlock, TableBlock, CodeBlock, ListBlock, ImageBlock,
                )
                if isinstance(block, ParagraphBlock):
                    parts.append(block.text)
                elif isinstance(block, HeadingBlock):
                    parts.append(f"{'#' * block.level} {block.text}")
                elif isinstance(block, CodeBlock):
                    parts.append(f"```{block.language}\n{block.code}\n```")
                elif isinstance(block, ListBlock):
                    for item in block.items:
                        parts.append(f"- {item}")
                elif isinstance(block, ImageBlock):
                    parts.append(block.caption or "[Image]")
                elif isinstance(block, TableBlock):
                    parts.append("[Table]")
            content = "\n\n".join(parts)

        if not content.strip():
            return []

        return [VectorChunk(
            index=0,
            content=content,
            embedding_text=content,
            block_type="DOCUMENT",
        )]

    def _to_block_chunk_config(
        self, options: ChunkingOptions, rows_per_chunk: int | None,
    ) -> BlockChunkConfig:
        """从传统 ChunkingOptions 派生 BlockChunkConfig（键名与 Java 端相同）"""
        cfg = options.to_config_map()

        max_chars = self._first_positive(cfg, "chunkSize", "targetChars", "maxChars")
        overlap = self._first_non_negative(cfg, "overlapSize", "overlapChars")
        if overlap >= max_chars:
            overlap = max(0, max_chars - 1)

        rows = rows_per_chunk or 10

        return BlockChunkConfig(
            max_chars=max_chars,
            overlap_chars=overlap,
            rows_per_chunk=rows,
            max_list_items=15,
            list_items_per_chunk=10,
        )

    @staticmethod
    def _first_positive(cfg: dict[str, int], *keys: str) -> int:
        """从配置字典中获取第一个正数值"""
        for key in keys:
            v = cfg.get(key)
            if v and v > 0:
                return v
        return StructuredChunkingService.DEFAULT_MAX_CHARS

    @staticmethod
    def _first_non_negative(cfg: dict[str, int], *keys: str) -> int:
        """从配置字典中获取第一个非负数值"""
        for key in keys:
            v = cfg.get(key)
            if v is not None and v >= 0:
                return v
        return StructuredChunkingService.DEFAULT_OVERLAP
