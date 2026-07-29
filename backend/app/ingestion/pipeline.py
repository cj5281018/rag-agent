"""文档摄取管线 —— 解析 → 分块 → 嵌入 → 存储(Milvus + SQLite)

流程:
    解析 → 分块 → 嵌入 → Milvus (向量 + BM25 全文索引) → SQLite 元数据更新

与旧版相比的变更:
  - 移除了 BM25IndexManager（BM25 由 Milvus 内置 FULLTEXT 索引替代）
  - 使用 SQLiteMetadataStore 替代 JSON-based MetadataStore
  - 使用 MilvusVectorStore 替代 ChromaVectorStore
  - 移除了独立的 BM25 索引步骤（Milvus 写入时自动计算 BM25 稀疏向量）
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from app.config import ChunkingConfig, EmbeddingConfig
from app.core.chunking.base import ChunkingMode, ChunkingOptions
from app.core.chunking.service import StructuredChunkingService
from app.core.embedding import EmbeddingService
from app.core.metadata import SQLiteMetadataStore
from app.core.vector_store import MilvusVectorStore
from app.models.chunk import VectorChunk
from app.models.schemas import IngestionResult

logger = logging.getLogger(__name__)


# ==================== 摄取管线 ====================


class IngestionPipeline:
    """文档摄取管线

    管线步骤:
      1. 解析器解析文件 → ParsedDocument（结构化 Block 列表）
      2. 分块服务切分 → VectorChunk 列表
      3. 注册文档到 SQLite → 获取 doc_id
      4. 嵌入服务生成稠密向量 → 填充 chunk.embedding
      5. 写入 Milvus（稠密向量 + BM25 稀疏向量同时建立）
      6. SQLite 更新分块计数
    """

    def __init__(
        self,
        parser_registry,
        chunking_service: StructuredChunkingService,
        embedding_service: EmbeddingService,
        vector_store: MilvusVectorStore,
        metadata_store: SQLiteMetadataStore,
        chunking_config: ChunkingConfig,
        embedding_config: EmbeddingConfig,
    ):
        """初始化摄取管线

        Args:
            parser_registry: 文件解析器注册表（根据文件扩展名获取对应解析器）
            chunking_service: 结构化分块服务（支持多种分块策略）
            embedding_service: 嵌入服务（BGE-M3，生成 1024 维稠密向量）
            vector_store: Milvus 向量存储
            metadata_store: SQLite 元数据存储
            chunking_config: 分块策略配置
            embedding_config: 嵌入模型配置
        """
        self._parser_registry = parser_registry
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._metadata_store = metadata_store
        self._chunking_config = chunking_config
        self._embedding_config = embedding_config

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        """按内容哈希查找文档（用于上传去重检测）"""
        return self._metadata_store.find_document_by_hash(kb_name, content_hash)

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """按文档 ID 查询文档信息"""
        return self._metadata_store.get_document_by_id(doc_id)

    async def ingest(
        self,
        file_path: str,
        kb_name: str,
        original_name: str | None = None,
        chunk_mode: str | None = None,
        content_hash: str = "",
    ) -> IngestionResult:
        """执行完整摄取流程

        Args:
            file_path: 上传文件的磁盘路径
            kb_name: 目标知识库名称
            original_name: 原始文件名（用于显示）
            chunk_mode: 分块策略模式（不指定则使用配置文件中的默认策略）
            content_hash: 文件内容 MD5 哈希（用于去重）

        Returns:
            IngestionResult: 包含分块数量、文档 ID、知识库名称和状态
        """
        logger.info("正在摄取: %s 到知识库 '%s'", file_path, kb_name)

        mode = ChunkingMode(chunk_mode) if chunk_mode else ChunkingMode(self._chunking_config.default_mode)

        # ── 1. 解析文件 ──
        parser = self._parser_registry.get_parser(file_path)
        if not parser:
            raise ValueError(f"未找到文件的解析器: {file_path}")
        if asyncio.iscoroutinefunction(parser.parse):
            doc = await parser.parse(file_path)
        else:
            doc = await asyncio.to_thread(parser.parse, file_path)
        logger.info("已解析: %d 个块, %d 个字符的回退文本", len(doc.blocks), len(doc.fallback_text))

        # ── 2. 分块 ──
        options = self._build_chunking_options(mode)
        rows_per_chunk = self._chunking_config.block_aware.rows_per_chunk
        chunks = self._chunking_service.chunk(
            blocks=doc.blocks, fallback_text=doc.fallback_text,
            mode=mode, options=options, rows_per_chunk=rows_per_chunk,
        )
        logger.info("已分块: %d 个块", len(chunks))
        if not chunks:
            return IngestionResult(chunk_count=0, kb_name=kb_name, status="ok")

        # ── 3. 在 SQLite 中注册文档 ──
        original_name = original_name or os.path.basename(file_path)
        doc_id = self._metadata_store.add_document(kb_name, file_path, original_name, content_hash)

        # 给每个分块绑定知识库和文档 ID
        for chunk in chunks:
            chunk.kb_name = kb_name
            chunk.doc_id = doc_id

        # ── 4. 生成稠密向量（BGE-M3） ──
        texts_to_embed = [c.embedding_text or c.content for c in chunks]
        embeddings = self._embedding_service.embed_batch(texts_to_embed)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        logger.info("已嵌入: %d 个向量 (维度=%d)", len(embeddings), self._embedding_service.dimension)

        # ── 5. 写入 Milvus ──
        # 同时建立稠密向量索引和 BM25 稀疏向量索引
        self._vector_store.add_chunks(kb_name, chunks)

        # ── 6. 更新 SQLite 元数据 ──
        # BM25 索引已由 Milvus 的 BM25 Function 自动处理，无需额外步骤
        self._metadata_store.update_chunk_count(kb_name, doc_id, len(chunks))

        return IngestionResult(chunk_count=len(chunks), doc_id=doc_id, kb_name=kb_name, status="ok")

    def delete_document(self, kb_name: str, doc_id: str) -> None:
        """删除文档（同时清理 Milvus 中的向量数据和 SQLite 中的元数据）"""
        self._vector_store.delete_document_chunks(kb_name, doc_id)
        self._metadata_store.delete_document(doc_id)
        logger.info("已从知识库 '%s' 删除文档 %s", kb_name, doc_id)

    def delete_kb(self, kb_name: str) -> None:
        """删除知识库及所有关联数据（Milvus 集合 + SQLite 记录）"""
        self._vector_store.delete_collection(kb_name)
        self._metadata_store.delete_kb(kb_name)
        logger.info("已删除知识库 '%s'", kb_name)

    def _build_chunking_options(self, mode: ChunkingMode) -> ChunkingOptions:
        """根据配置构建分块参数"""
        if mode == ChunkingMode.FIXED_SIZE:
            cfg = self._chunking_config.fixed_size
            return ChunkingOptions(mode=mode, chunk_size=cfg.chunk_size, overlap_size=cfg.overlap)
        elif mode == ChunkingMode.STRUCTURE_AWARE:
            cfg = self._chunking_config.structure_aware
            return ChunkingOptions(
                mode=mode, chunk_size=cfg.target_chars,
                target_chars=cfg.target_chars, min_chars=cfg.min_chars,
                max_chars=cfg.max_chars, overlap_size=cfg.overlap,
            )
        else:
            cfg = self._chunking_config.block_aware
            return ChunkingOptions(
                mode=mode, chunk_size=cfg.max_chars,
                overlap_size=cfg.overlap, max_chars=cfg.max_chars,
            )
