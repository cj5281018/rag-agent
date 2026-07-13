"""固定大小文本分块器 —— 基于 LlamaIndex SentenceSplitter

按语义句子分割文本，可配置重叠。
使用 LlamaIndex 的 SentenceSplitter，相比旧版字符级硬切更语义友好。
"""

from __future__ import annotations

import logging
from typing import Pattern

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategy, VectorChunk

logger = logging.getLogger(__name__)


class FixedSizeTextChunker(ChunkingStrategy):
    """固定大小文本分块器（基于 LlamaIndex SentenceSplitter）

    将文本分割为约 chunk_size 字符的块，块之间有 overlap 字符的重叠。
    基于分句边界（句号/问号/换行）对齐，比旧版字符级硬切更语义完整。
    """

    def get_mode(self) -> ChunkingMode:
        return ChunkingMode.FIXED_SIZE

    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """执行固定大小分块"""
        if not text or not text.strip():
            return []

        splitter = SentenceSplitter(
            chunk_size=options.chunk_size,
            chunk_overlap=options.overlap_size,
        )
        nodes = splitter.get_nodes_from_documents([Document(text=text)])

        result: list[VectorChunk] = []
        for i, node in enumerate(nodes):
            result.append(VectorChunk(
                index=i,
                content=node.text,
                embedding_text=node.text,
                block_type="PARAGRAPH",
            ))

        return result
