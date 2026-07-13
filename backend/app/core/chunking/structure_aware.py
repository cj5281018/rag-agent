"""结构感知文本分块器 —— 基于 LlamaIndex MarkdownNodeParser

基于 Markdown 结构的分块，将文本分割为结构段
（标题、代码围栏、段落），保留标题层级和代码围栏原子性。

使用 LlamaIndex 的 MarkdownNodeParser，原生支持 Markdown 结构。
"""

from __future__ import annotations

import logging

from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import Document

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategy, VectorChunk

logger = logging.getLogger(__name__)


class StructureAwareTextChunker(ChunkingStrategy):
    """结构感知文本分块器（基于 LlamaIndex MarkdownNodeParser）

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

        parser = MarkdownNodeParser()
        nodes = parser.get_nodes_from_documents([Document(text=text)])

        result: list[VectorChunk] = []
        for i, node in enumerate(nodes):
            content = node.text.strip()
            if not content:
                continue
            result.append(VectorChunk(
                index=i,
                content=content,
                embedding_text=content,
                block_type="STRUCTURE_AWARE",
            ))

        return result
