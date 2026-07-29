"""FastAPI 应用入口点

组装所有组件:
    - LLMClient（DeepSeek API）
    - EmbeddingService（BGE-M3 本地）
    - MilvusVectorStore（Milvus Lite + FULLTEXT 全文检索）
    - IngestionPipeline
    - RetrievalEngine（Milvus 混合检索 + Cross-Encoder 重排序）
    - StreamChatPipeline
    - 所有 API 路由器
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config

# ── Core 服务 ──────────────────────────────────────────
from app.core.callbacks import setup_callbacks
from app.core.chunking.base import ChunkingStrategyFactory
from app.core.chunking.block_aware import BlockAwareChunkerDispatcher, BlockChunkConfig
from app.core.chunking.fixed_size import FixedSizeTextChunker
from app.core.chunking.service import StructuredChunkingService
from app.core.chunking.semantic_recursive import SemanticRecursiveChunker
from app.core.chunking.structure_aware import StructureAwareTextChunker
from app.core.embedding import EmbeddingService
from app.core.intent import IntentRouter
from app.core.llm import LLMClient
from app.core.memory import ConversationMemoryService
from app.core.metadata import SQLiteMetadataStore
from app.core.pipeline import StreamChatPipeline
from app.core.prompt import RAGPromptService, PromptTemplateLoader
from app.core.retrieval.engine import RetrievalEngine
from app.core.retrieval.rerank import CrossEncoderReranker
from app.core.rewrite import HyDe, QueryRewriteService
from app.core.trace import TraceStore
from app.core.vector_store import MilvusVectorStore

# ── 摄取管线 ──────────────────────────────────────────
from app.ingestion.loader import FileLoader
from app.ingestion.parsers import ParserRegistry, PDFParser
from app.ingestion.pipeline import IngestionPipeline

# ── API 路由 ──────────────────────────────────────────
from app.api import chat, ingestion, knowledge, conversations
from app.api import conversations as conv_api, trace as trace_api

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class AppState:
    """应用全局单例 —— 启动时通过依赖注入组装"""

    def __init__(self):
        self.config: Config | None = None
        self.llm_client = None
        self.embedding_service = None
        self.vector_store = None
        self.metadata_store = None
        self.parser_registry = None
        self.chunking_factory = None
        self.block_dispatcher = None
        self.chunking_service = None
        self.file_loader = None
        self.ingestion_pipeline = None
        self.rewrite_service = None
        self.intent_router = None
        self.reranker = None
        self.retrieval_engine = None
        self.memory_service = None
        self.prompt_service = None
        self.chat_pipeline = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动：组装所有组件。关闭：清理资源"""
    logger.info("=" * 60)
    logger.info("RAGent-Python 正在启动...")
    logger.info("=" * 60)

    # 1. 配置
    cfg_path = Path("config.yaml")
    state.config = Config.from_yaml(str(cfg_path))
    state.config.resolve_paths()
    logger.info("已加载配置: %s", cfg_path.resolve())

    # 2. 确保存储目录存在
    for d in [state.config.ingestion.upload_dir,
              "storage/bm25", "storage", "storage/metadata",
              "storage/conversations", state.config.trace.persist_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # 3. AI 核心: LLM + Embedding
    state.llm_client = LLMClient(state.config.deepseek)
    logger.info("LLM: %s", state.config.deepseek.chat_model)

    state.embedding_service = EmbeddingService(state.config.embedding)
    logger.info("Embedding: %s (维度=%d)", state.config.embedding.model_name, state.config.embedding.dimension)

    # 4. LlamaIndex 全局回调（Token 计数 + 耗时日志）
    setup_callbacks()

    # 5. Trace 存储
    trace_store = TraceStore(
        state.config.trace.persist_dir,
        max_days=state.config.trace.max_days,
    ) if state.config.trace.enabled else None

    # 6. 向量存储（Milvus Lite）
    state.vector_store = MilvusVectorStore(
        milvus_config=state.config.milvus,
        embedding_dim=state.config.embedding.dimension,
    )
    logger.info("Milvus Lite: %s (全文检索=%s)",
                state.config.milvus.uri, state.config.milvus.fulltext_enabled)

    # 7. 元数据存储（SQLite）
    state.metadata_store = SQLiteMetadataStore("storage/metadata/metadata.db")

    # 8. 分块策略
    state.chunking_factory = ChunkingStrategyFactory()
    state.chunking_factory.register(FixedSizeTextChunker())
    state.chunking_factory.register(StructureAwareTextChunker())
    state.chunking_factory.register(SemanticRecursiveChunker(
        chunk_size=state.config.chunking.semantic_recursive.chunk_size,
        overlap=state.config.chunking.semantic_recursive.overlap,
        min_chunk_chars=state.config.chunking.semantic_recursive.min_chunk_chars,
    ))

    bc_cfg = state.config.chunking.block_aware
    state.block_dispatcher = BlockAwareChunkerDispatcher(BlockChunkConfig(
        max_chars=bc_cfg.max_chars, overlap_chars=bc_cfg.overlap,
        rows_per_chunk=bc_cfg.rows_per_chunk,
        max_list_items=bc_cfg.max_list_items, list_items_per_chunk=bc_cfg.list_items_per_chunk,
        min_chunk_chars=bc_cfg.min_chunk_chars,
    ))

    state.chunking_service = StructuredChunkingService(state.chunking_factory, state.block_dispatcher)

    # 9. 解析器
    PDFParser.set_ocr_config(state.config.ocr.model_dump() if state.config.ocr.api_url else None)
    state.parser_registry = ParserRegistry()

    # 10. 文件加载器
    state.file_loader = FileLoader(state.config.ingestion.upload_dir)

    # 11. 摄取管线（不再需要 BM25IndexManager）
    state.ingestion_pipeline = IngestionPipeline(
        parser_registry=state.parser_registry,
        chunking_service=state.chunking_service,
        embedding_service=state.embedding_service,
        vector_store=state.vector_store,
        metadata_store=state.metadata_store,
        chunking_config=state.config.chunking,
        embedding_config=state.config.embedding,
    )

    # 12. 查询改写
    state.rewrite_service = QueryRewriteService(state.llm_client, state.config.query_rewrite)

    # 13. 意图路由
    state.intent_router = IntentRouter(state.embedding_service)
    for kb in state.metadata_store.list_kbs():
        name = kb.get("name", "")
        desc = kb.get("description", name)
        state.intent_router.register_kb(name, desc)
    logger.info("意图路由器: %d 个知识库已注册", len(state.metadata_store.list_kbs()))

    # 14. 检索组件
    if state.config.reranker.model_name:
        state.reranker = CrossEncoderReranker(
            state.config.reranker.model_name, state.config.reranker.device,
        )

    state.retrieval_engine = RetrievalEngine(
        vector_store=state.vector_store,
        embedding_service=state.embedding_service,
        reranker=state.reranker,
        top_k=state.config.vector.default_top_k,
        vector_multiplier=state.config.vector.candidate_multiplier,
        rrf_k=state.config.fusion.rrf_k,
        candidate_limit=state.config.fusion.candidate_limit,
        sentence_window=state.config.sentence_window,
        metadata_filter=state.config.metadata_filter,
    )
    logger.info("检索引擎: Milvus 混合检索, 句子窗口=%s, 元数据过滤=%s",
                state.config.sentence_window.enabled, state.config.metadata_filter.enabled)

    # 15. 记忆服务
    state.memory_service = ConversationMemoryService(
        state.llm_client, state.config.memory, "storage/conversations",
    )

    # 16. Prompt 服务
    template_loader = PromptTemplateLoader("templates")
    state.prompt_service = RAGPromptService(template_loader)

    # 17. 聊天管线
    # 初始化 HyDE 假设文档生成器（用 LLM 生成假设文档，提高检索精度）
    state.hyde = HyDe(state.llm_client)

    state.chat_pipeline = StreamChatPipeline(
        llm=state.llm_client,
        hyde=state.hyde,
        embedding_service=state.embedding_service,
        vector_store=state.vector_store,
        rewrite=state.rewrite_service,
        intent_router=state.intent_router,
        retrieval=state.retrieval_engine,
        memory=state.memory_service,
        prompt=state.prompt_service,
        trace_store=trace_store,
    )

    # 18. API 路由器
    chat.init(state.chat_pipeline, memory=state.memory_service)
    ingestion.init(state.ingestion_pipeline, state.file_loader)
    knowledge.init(state.ingestion_pipeline, state.metadata_store, vector_store=state.vector_store)
    conversations.init(state.memory_service)
    if trace_store:
        trace_api.init(trace_store)

    logger.info("=" * 60)
    logger.info("启动完成 —— 已准备好服务!")
    logger.info("=" * 60)

    yield
    logger.info("正在关闭 RAGent-Python...")


app = FastAPI(
    title="RAGent-Python",
    description="Python RAG 智能问答系统 (Milvus Lite + SQLite)",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(ingestion.router)
app.include_router(knowledge.router)
app.include_router(conv_api.router)
app.include_router(trace_api.router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "0.2.0",
        "llm_ready": state.llm_client is not None,
        "embedding_ready": state.embedding_service is not None,
        "milvus_ready": state.vector_store is not None,
        "metadata_ready": state.metadata_store is not None,
        "pipeline_ready": state.chat_pipeline is not None,
    }


def main():
    cfg = state.config or Config()
    uvicorn.run(
        "app.main:app",
        host=cfg.server.host,
        port=cfg.server.port,
        reload=True,
        log_level=cfg.logging.level.lower(),
    )


if __name__ == "__main__":
    main()
