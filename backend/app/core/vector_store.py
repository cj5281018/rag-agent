"""Milvus Lite 向量存储封装 —— 替代 ChromaVectorStore

使用 pymilvus 3.x 的 MilvusClient API，通过 Milvus Lite 内嵌模式运行。
不需要独立的 Milvus 服务进程，数据直接持久化到本地文件。

核心特性：
  1. 集合管理：每个知识库一个集合，自动创建含 BM25 Function 的 Schema
  2. BM25 全文检索：通过 Milvus 3.x 的 Function + SPARSE_FLOAT_VECTOR 实现
  3. 混合检索：一次 hybrid_search 调用同时执行稠密向量 + BM25 稀疏向量检索
  4. 自动 RRF 融合：Milvus 内置 RRFRanker，无需手动实现

与旧版 ChromaVectorStore 的 API 保持兼容，调用方不需要改动。
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any, Sequence

from pymilvus import (
    AnnSearchRequest,   # 近似最近邻搜索请求，用于 hybrid_search
    DataType,           # 字段类型枚举（VARCHAR, FLOAT_VECTOR, SPARSE_FLOAT_VECTOR 等）
    Function,           # Milvus 3.x 内置函数（如 BM25 文本→稀疏向量转换）
    FunctionType,       # 函数类型枚举（BM25 等）
    MilvusClient,       # Milvus 3.x 推荐客户端 API（替代旧版 ORM 风格 API）
    RRFRanker,          # 倒数排名融合（Reciprocal Rank Fusion），用于混合检索结果融合
)

from app.config import MilvusConfig
from app.models.chunk import VectorChunk
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class MilvusVectorStore:
    """Milvus Lite 向量存储

    每个知识库对应一个 Milvus 集合（Collection），集合命名规则为 kb_ + 知识库名称。
    集合 Schema 包含 BM25 Function，实现从文本到稀疏向量的自动转换。

    集合字段说明:
      - chunk_id (VARCHAR PK): 分块唯一标识
      - content (VARCHAR, enable_analyzer=True): 分块文本，启用分词器
      - embedding_text (VARCHAR): 实际用于显示的文本（可能不同于 content）
      - embedding (FLOAT_VECTOR, 1024维): BGE-M3 稠密向量
      - sparse_embedding (SPARSE_FLOAT_VECTOR): BM25 Function 自动生成
      - kb_name / doc_id / block_type / chunk_index / section_context: 标量过滤字段
      - enabled (BOOL): 分块启用/禁用状态
    """

    def __init__(
        self,
        milvus_config: MilvusConfig,
        embedding_dim: int = 1024,
    ):
        """初始化 MilvusVectorStore

        Args:
            milvus_config: Milvus 配置（URI、集合前缀、索引参数等）
            embedding_dim: 嵌入向量维度（默认 1024，与 BGE-M3 一致）
        """
        self._config = milvus_config
        self._embedding_dim = embedding_dim
        self._client: MilvusClient | None = None  # 延迟初始化，按需连接

    # ── 连接管理 ──────────────────────────────

    def _get_client(self) -> MilvusClient:
        """获取或创建 MilvusClient 实例（延迟连接 + 自动重连）

        Milvus Lite 的 URI 是一个本地文件路径，首次连接时自动启动内嵌服务。
        注意：Milvus Lite 同一时间只允许一个进程连接。

        长时间阻塞操作后（如 OCR、嵌入计算），gRPC 连接可能被断开。
        每次调用时通过轻量探测检查连接状态，断开时自动重建连接。
        """
        if self._client is None:
            self._connect()
        else:
            # 探测连接是否存活（轻量操作：list_collections）
            try:
                self._client.list_collections()
            except Exception:
                logger.warning("Milvus 连接已断开，正在重连...")
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
                self._connect()
        return self._client

    def _connect(self) -> None:
        """建立新的 Milvus 连接"""
        uri = self._config.uri
        os.makedirs(os.path.dirname(uri), exist_ok=True)
        self._client = MilvusClient(uri)
        logger.info("Milvus Lite 已连接: %s", uri)

    def _ensure_connected(self) -> bool:
        """检查连接是否存活，如果断开则重连

        长时间阻塞操作（如 OCR、嵌入计算）后，Milvus gRPC 连接可能被断开。
        通过尝试一个简单操作来探测连接状态，失败时重建连接。
        """
        if self._client is None:
            self._connect()
            return True
        try:
            # 探测连接：列出所有集合（轻量操作）
            self._client.list_collections()
            return True
        except Exception:
            logger.warning("Milvus 连接已断开，正在重连...")
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._connect()
            return True

    def close(self) -> None:
        """关闭 Milvus 连接，释放资源"""
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("Milvus 连接已关闭")

    # ── Schema 工厂 ──────────────────────────

    def _create_kb_schema(self) -> Any:
        """创建知识库集合的 Schema（含 BM25 Function）

        BM25 Function 是 Milvus 3.x 的关键新特性：
          - 输入：content 字段（VARCHAR，需 enable_analyzer=True 启用内置分词器）
          - 输出：sparse_embedding 字段（SPARSE_FLOAT_VECTOR）
          - 行为：插入数据时自动将 content 文本转为 BM25 稀疏向量
          - 效果：查询时可直接对 sparse_embedding 字段做 BM25 相似度搜索

        注意：插入数据时不需要提供 sparse_embedding 值，Milvus 自动计算。
        """
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)

        # 主键
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True)

        # BM25 全文检索相关字段
        # enable_analyzer=True 告诉 Milvus 对这个字段进行分词（CJK 分词器支持中文）
        schema.add_field("content", DataType.VARCHAR, max_length=8192, enable_analyzer=True)

        # 显示文本（可能包含上下文信息，与 content 字段分开存储）
        schema.add_field("embedding_text", DataType.VARCHAR, max_length=8192)

        # 稠密向量（BGE-M3 生成，1024 维）
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self._embedding_dim)

        # BM25 稀疏向量（由 Function 自动生成，不需手动提供）
        schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

        # 标量过滤字段
        schema.add_field("kb_name", DataType.VARCHAR, max_length=256)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("block_type", DataType.VARCHAR, max_length=32)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("section_context", DataType.VARCHAR, max_length=1024)
        schema.add_field("enabled", DataType.BOOL, default_value=True)

        # 句子窗口检索字段（Phase 2）：存储前后窗口文本，检索后替换
        schema.add_field("prev_window", DataType.VARCHAR, max_length=8192)
        schema.add_field("next_window", DataType.VARCHAR, max_length=8192)

        # Section 关联字段（语义递归分块用）
        schema.add_field("section_id", DataType.VARCHAR, max_length=256)
        schema.add_field("chunk_order", DataType.INT64)

        # 文档级元数据字段（Phase 3）：用于结构化过滤
        schema.add_field("doc_title", DataType.VARCHAR, max_length=512)
        schema.add_field("doc_authors", DataType.VARCHAR, max_length=512)
        schema.add_field("doc_year", DataType.VARCHAR, max_length=16)

        # BM25 Function: 自动将 content 文本转为 sparse_embedding 稀疏向量
        # 搜索时对 sparse_embedding 使用 metric_type="BM25" 做全文检索
        fn = Function(
            name="bm25_fn",
            function_type=FunctionType.BM25,
            input_field_names=["content"],
            output_field_names=["sparse_embedding"],
        )
        schema.add_function(fn)
        return schema

    def _create_kb_indexes(self, collection_name: str) -> None:
        """为集合创建索引

        创建两种索引：
          1. embedding → IVF_FLAT 索引（稠密向量近似搜索）
          2. sparse_embedding → SPARSE_INVERTED_INDEX 索引（BM25 全文搜索）
        """
        client = self._get_client()
        index_p = MilvusClient.prepare_index_params()

        # 稠密向量索引：使用 IVF_FLAT（倒排文件 + 精确距离计算）
        index_p.add_index(
            "embedding",
            index_type=self._config.index_type,
            metric_type=self._config.dense_metric,
            params=self._config.index_param,
        )

        # 稀疏向量索引：BM25 全文检索专用索引类型
        index_p.add_index(
            "sparse_embedding",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
        )

        client.create_index(collection_name, index_p)

    # ── 集合管理 ──────────────────────────────

    def _collection_name(self, kb_name: str) -> str:
        """将知识库名称转为 Milvus 集合名称

        Milvus 集合名支持字母、数字、下划线、连字符和 Unicode 字符。
        只在包含空格或路径分隔符等特殊字符时使用 MD5 hash。
        这样做是为了保证与迁移脚本创建的集合名称一致。
        """
        prefix = self._config.collection_prefix
        # 如果名称含明显问题字符（空格、路径分隔符等），用 hash 替代
        if re.search(r"[\s/\\]", kb_name):
            short_hash = hashlib.md5(kb_name.encode()).hexdigest()[:12]
            return f"{prefix}kb_{short_hash}"
        return f"{prefix}{kb_name}"

    def get_or_create_collection(self, kb_name: str) -> str:
        """获取或创建知识库对应的 Milvus 集合

        如果集合已存在，确保其处于已加载状态（跨进程场景需要重新 load）。
        如果集合不存在，使用预定义的 Schema 创建并建立索引。

        Returns:
            集合名称（字符串）
        """
        client = self._get_client()
        name = self._collection_name(kb_name)

        if client.has_collection(name):
            # 确保集合已加载到内存中（Milvus 重启或跨进程需要重新 load）
            client.load_collection(name)
            return name

        # 创建新集合（含 Schema 和 BM25 Function）
        schema = self._create_kb_schema()
        client.create_collection(name, schema=schema)
        self._create_kb_indexes(name)
        logger.info("已创建集合: %s (知识库: %s)", name, kb_name)
        return name

    def delete_collection(self, kb_name: str) -> None:
        """删除集合及其所有向量数据"""
        client = self._get_client()
        name = self._collection_name(kb_name)
        if client.has_collection(name):
            client.drop_collection(name)
            logger.info("已删除集合: %s", name)
        else:
            logger.warning("集合未找到: %s", name)

    def list_collections(self) -> list[str]:
        """列出所有前缀匹配的知识库集合名称（去掉前缀后返回）"""
        client = self._get_client()
        prefix = self._config.collection_prefix
        collections: list[str] = []
        for name in client.list_collections():
            if name.startswith(prefix):
                collections.append(name[len(prefix):])
        return collections

    # ── 数据操作 ──────────────────────────────

    def add_chunks(self, kb_name: str, chunks: Sequence[VectorChunk]) -> None:
        """向集合中插入分块数据

        每个分块包含文本内容、稠密向量和标量元数据。
        sparse_embedding 由 BM25 Function 自动生成，不需在 entities 中提供。

        Args:
            kb_name: 知识库名称
            chunks: VectorChunk 列表（已包含预计算的 embedding）
        """
        if not chunks:
            return

        name = self.get_or_create_collection(kb_name)
        client = self._get_client()

        entities = []
        for c in chunks:
            entities.append({
                "chunk_id": c.chunk_id,
                "content": c.content,
                "embedding_text": c.embedding_text or c.content,
                "embedding": c.embedding if c.embedding else [0.0] * self._embedding_dim,
                "kb_name": c.kb_name or kb_name,
                "doc_id": c.doc_id or "",
                "block_type": c.block_type or "",
                "chunk_index": c.index,
                "section_context": c.section_context or "",
                "enabled": True,
                # 句子窗口字段（Phase 2）
                "prev_window": getattr(c, "prev_window", ""),
                "next_window": getattr(c, "next_window", ""),
                # Section 关联字段（语义递归分块用）
                "section_id": getattr(c, "section_id", ""),
                "chunk_order": getattr(c, "chunk_order", 0),
                # 文档元数据字段（Phase 3）
                "doc_title": getattr(c, "doc_title", ""),
                "doc_authors": getattr(c, "doc_authors", ""),
                "doc_year": getattr(c, "doc_year", ""),
            })

        client.insert(name, entities)
        logger.info("已向集合 '%s' 插入 %d 个分块", name, len(chunks))

    def delete_chunks(self, kb_name: str, chunk_ids: list[str]) -> None:
        """按 chunk_id 列表删除指定分块

        使用 Milvus 的表达式删除语法：chunk_id in ["id1", "id2"]
        """
        try:
            client = self._get_client()
            name = self._collection_name(kb_name)
            if client.has_collection(name):
                client.load_collection(name)
                id_set = '", "'.join(chunk_ids)
                client.delete(name, f'chunk_id in ["{id_set}"]')
            logger.info("已从 '%s' 删除 %d 个分块", name, len(chunk_ids))
        except Exception as e:
            logger.warning("删除分块失败: %s", e)

    def delete_document_chunks(self, kb_name: str, doc_id: str) -> None:
        """删除指定文档的所有分块（通过 doc_id 过滤）

        当文档被删除时，其所有分块需要从向量库中移除。
        """
        try:
            client = self._get_client()
            name = self._collection_name(kb_name)
            if client.has_collection(name):
                client.load_collection(name)
                client.delete(name, f'doc_id == "{doc_id}"')
            logger.info("已从 '%s' 删除文档 '%s' 的所有分块", name, doc_id)
        except Exception as e:
            logger.warning("删除文档分块失败: %s", e)

    # ── 搜索 ──────────────────────────────────

    def search(
        self,
        kb_name: str,
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 10,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """在单个知识库中执行混合检索

        检索策略：
          1. 如果配置了全 文检索且提供了 query_text，执行混合检索（稠密 + BM25）
          2. 否则只执行稠密向量检索
          3. 降级策略：hybrid_search 失败时自动回退为纯向量检索

        混合检索流程（Milvus 内部完成）：
          1. 对 embedding 字段做 ANN 搜索（内积距离）
          2. 对 sparse_embedding 字段做 BM25 搜索
          3. 使用 RRFRanker(k=60) 融合两个通道的结果
          4. 返回 top_k 个结果

        Args:
            kb_name: 知识库名称
            query_embedding: 查询文本的稠密向量（由 EmbeddingService 预计算）
            query_text: 原始查询文本（传给 Milvus 做 BM25 全文检索）
            top_k: 返回结果数
            expr: 额外的标量过滤表达式（如 'block_type == "PARAGRAPH"'）

        Returns:
            RetrievedChunk 列表，按相关性得分降序排列
        """
        client = self._get_client()
        name = self._collection_name(kb_name)

        if not client.has_collection(name):
            return []

        # 构建过滤表达式：默认只搜索 enabled=True 的活跃分块
        filter_expr = "enabled == True"
        if expr:
            filter_expr = f"({filter_expr}) and ({expr})"

        # ── 1. 稠密向量检索请求 ──
        if query_embedding is None:
            query_embedding = [0.0] * self._embedding_dim
        dense_req = AnnSearchRequest(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": self._config.dense_metric, "params": {"nprobe": 10}},
            limit=top_k * 3,      # 候选集扩大，给 RRF 融合更多素材
            expr=filter_expr,      # 过滤表达式直接传入搜索请求
        )

        reqs = [dense_req]

        # ── 2. BM25 全文检索请求（可选） ──
        if self._config.fulltext_enabled and query_text:
            try:
                sparse_req = AnnSearchRequest(
                    data=[query_text],
                    anns_field="sparse_embedding",
                    param={"metric_type": "BM25"},
                    limit=top_k * 2,
                    expr=filter_expr,
                )
                reqs.append(sparse_req)
            except Exception as e:
                logger.warning("BM25 检索请求失败，降级为纯向量: %s", e)

        # ── 3. 执行混合检索 ──
        try:
            # hybrid_search 是 Milvus 3.x 的核心能力，一次调用完成多通道检索 + 融合
            results = client.hybrid_search(
                collection_name=name,
                reqs=reqs,                 # 多个 AnnSearchRequest
                ranker=RRFRanker(k=60),    # RRF 融合器（k 值控制融合强度）
                limit=top_k,
                output_fields=["*"],       # 返回所有字段
            )
        except Exception as e:
            # 降级：hybrid_search 可能因为 FULLTEXT 索引问题失败，回退到纯向量检索
            logger.warning("混合检索失败，降级为纯向量检索: %s", e)
            results = client.search(
                collection_name=name,
                data=[query_embedding],
                anns_field="embedding",
                search_params={"metric_type": self._config.dense_metric, "params": {"nprobe": 10}},
                limit=top_k,
                output_fields=["*"],
                filter=filter_expr,
            )
            return self._milvus_search_to_chunks(results, kb_name)

        return self._milvus_hybrid_to_chunks(results, kb_name)

    def search_multi(
        self,
        kb_names: list[str],
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 10,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """跨多个知识库并行搜索并合并结果

        在每个知识库中分别执行 search()，收集所有结果后按分数降序排列。
        支持 Phase 3 元数据过滤（通过 expr 参数传入过滤表达式）。

        Args:
            kb_names: 知识库名称列表
            query_embedding: 查询稠密向量
            query_text: 查询文本（供 BM25 使用）
            top_k: 每个知识库返回的结果数（合并后截断）
            expr: 可选，Milvus 过滤表达式（用于元数据过滤）

        Returns:
            RetrievedChunk 列表，全局按分数降序排列，最多 top_k 条
        """
        if not kb_names:
            return []

        all_chunks: list[RetrievedChunk] = []
        for kb_name in kb_names:
            try:
                chunks = self.search(
                    kb_name=kb_name,
                    query_embedding=query_embedding,
                    query_text=query_text,
                    top_k=top_k,
                    expr=expr,  # Phase 3：元数据过滤表达式
                )
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning("知识库 '%s' 搜索失败: %s", kb_name, e)

        # 全局排序后截断
        all_chunks.sort(key=lambda c: c.score, reverse=True)
        return all_chunks[:top_k]

    # ── 管理操作 ──────────────────────────────

    def list_chunks(
        self, kb_name: str, limit: int = 50, offset: int = 0,
    ) -> tuple[list[dict], int]:
        """列出知识库中的分块（带分页，用于管理后台展示）

        使用 Milvus query() 接口做分页查询，同时返回总数。

        Returns:
            (chunks_list, total_count)
            chunks_list: 每个元素为 dict，包含 chunk_id、content、block_type 等
            total_count: 集合中的分块总数
        """
        try:
            client = self._get_client()
            name = self._collection_name(kb_name)
            if not client.has_collection(name):
                return [], 0
            client.load_collection(name)

            # 查询总数
            total_res = client.query(
                collection_name=name,
                filter="chunk_id != ''",
                output_fields=["count(*)"],
            )
            total_count = total_res[0]["count(*)"] if total_res else 0

            # 分页查询
            results = client.query(
                collection_name=name,
                filter="chunk_id != ''",
                output_fields=[
                    "chunk_id", "content", "block_type", "doc_id",
                    "kb_name", "chunk_index", "enabled",
                ],
                limit=limit,
                offset=offset,
            )

            chunks = []
            for r in results:
                chunks.append({
                    "chunk_id": r.get("chunk_id", ""),
                    "content": r.get("content", ""),
                    "block_type": r.get("block_type", ""),
                    "doc_id": r.get("doc_id", ""),
                    "kb_name": r.get("kb_name", kb_name),
                    "chunk_index": r.get("chunk_index", 0),
                    "enabled": r.get("enabled", True),
                    "score": 0.0,
                })

            return chunks, total_count
        except Exception as e:
            logger.warning("列出分块失败: %s", e)
            return [], 0

    def toggle_chunk(self, kb_name: str, chunk_id: str, enabled: bool) -> bool:
        """启用/禁用一个分块

        使用 upsert 操作更新分块的 enabled 字段。
        禁用的分块在搜索时会被 filter_expr="enabled == True" 过滤掉。

        Args:
            kb_name: 知识库名称
            chunk_id: 分块 ID
            enabled: True=启用, False=禁用

        Returns:
            操作是否成功
        """
        try:
            client = self._get_client()
            name = self._collection_name(kb_name)
            # upsert: 如果 chunk_id 存在则更新指定字段，否则插入
            client.upsert(name, [{"chunk_id": chunk_id, "enabled": enabled}])
            logger.info("已%s分块: %s", "启用" if enabled else "禁用", chunk_id)
            return True
        except Exception as e:
            logger.warning("切换分块状态失败: %s", e)
            return False

    # ── 结果解析 ──────────────────────────────

    @staticmethod
    def _milvus_hybrid_to_chunks(
        results: list[list[Any]],
        kb_name: str,
    ) -> list[RetrievedChunk]:
        """将 Milvus hybrid_search 结果转为 RetrievedChunk 列表

        hybrid_search 返回格式：list[list[Hit]]
          - 外层列表：每个元素对应一次查询（此处单查询，故只有一个元素）
          - 内层列表：查询结果列表
          - Hit 对象包含 .id, .distance, .entity 三个属性

        score 转换：distance → 1/(1+distance)，将距离转为 0~1 之间的相似度分数
        """
        chunks: list[RetrievedChunk] = []
        if not results or not results[0]:
            return chunks

        for hit in results[0]:
            distance = getattr(hit, "distance", 0.0)
            try:
                score = 1.0 / (1.0 + float(distance))
            except (ValueError, TypeError):
                score = 0.0

            entity = getattr(hit, "entity", {})
            chunks.append(RetrievedChunk(
                id=getattr(hit, "id", ""),
                text=entity.get("content", ""),
                score=score,
                metadata=entity,
                kb_name=entity.get("kb_name", kb_name),
                doc_id=entity.get("doc_id", ""),
            ))
        return chunks

    @staticmethod
    def _milvus_search_to_chunks(
        results: list[list[Any]],
        kb_name: str,
    ) -> list[RetrievedChunk]:
        """将 Milvus search（纯向量检索）结果转为 RetrievedChunk 列表

        与 _milvus_hybrid_to_chunks 格式相同，用于降级回退时的结果解析。
        """
        chunks: list[RetrievedChunk] = []
        if not results or not results[0]:
            return chunks

        for hit in results[0]:
            distance = getattr(hit, "distance", 0.0)
            try:
                score = 1.0 / (1.0 + float(distance))
            except (ValueError, TypeError):
                score = 0.0

            entity = getattr(hit, "entity", {})
            chunks.append(RetrievedChunk(
                id=getattr(hit, "id", ""),
                text=entity.get("content", ""),
                score=score,
                metadata=entity,
                kb_name=entity.get("kb_name", kb_name),
                doc_id=entity.get("doc_id", ""),
            ))
        return chunks
