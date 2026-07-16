"""FastAPI 应用入口点

组装所有组件（使用 LangChain/LlamaIndex 框架）:
    - LLMClient（DeepSeek API）
    - EmbeddingService（BGE-M3 本地）
    - ChromaVectorStore
    - IngestionPipeline（LlamaIndex）
    - RetrievalEngine
    - StreamChatPipeline
    - 所有 API 路由器
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config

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
        self.chroma_client: chromadb.ClientAPI | None = None
        self.llm_client = None
        self.embedding_service = None
        self.vector_store = None
        self.bm25_index = None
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
    for d in [state.config.chromadb.persist_dir, state.config.ingestion.upload_dir,
              "storage/bm25", "storage"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # 3. ChromaDB
    state.chroma_client = chromadb.PersistentClient(path=state.config.chromadb.persist_dir)
    logger.info("ChromaDB: %s", state.config.chromadb.persist_dir)

    # 4. AI 核心: LLM + Embedding
    from app.core.llm import LLMClient
    state.llm_client = LLMClient(state.config.deepseek)
    logger.info("LLM: %s", state.config.deepseek.chat_model)

    from app.core.embedding import EmbeddingService
    state.embedding_service = EmbeddingService(state.config.embedding)
    logger.info("Embedding: %s (维度=%d)", state.config.embedding.model_name, state.config.embedding.dimension)

    # 5. LlamaIndex 全局回调（Token 计数 + 耗时日志）
    from app.core.callbacks import setup_callbacks
    setup_callbacks()

    # 6. 向量存储
    from app.core.vector_store import ChromaVectorStore
    state.vector_store = ChromaVectorStore(
        state.config.chromadb, state.embedding_service, state.chroma_client,
    )

    # 7. 分块策略
    from app.core.chunking.base import ChunkingStrategyFactory
    from app.core.chunking.fixed_size import FixedSizeTextChunker
    from app.core.chunking.structure_aware import StructureAwareTextChunker
    from app.core.chunking.block_aware import BlockAwareChunkerDispatcher, BlockChunkConfig

    state.chunking_factory = ChunkingStrategyFactory()
    state.chunking_factory.register(FixedSizeTextChunker())
    state.chunking_factory.register(StructureAwareTextChunker())

    bc_cfg = state.config.chunking.block_aware
    state.block_dispatcher = BlockAwareChunkerDispatcher(BlockChunkConfig(
        max_chars=bc_cfg.max_chars, overlap_chars=bc_cfg.overlap,
        rows_per_chunk=bc_cfg.rows_per_chunk,
        max_list_items=bc_cfg.max_list_items, list_items_per_chunk=bc_cfg.list_items_per_chunk,
    ))

    from app.core.chunking.service import StructuredChunkingService
    state.chunking_service = StructuredChunkingService(state.chunking_factory, state.block_dispatcher)

    # 8. 数据存储: BM25 + 元数据
    from app.ingestion.pipeline import BM25IndexManager, MetadataStore
    state.bm25_index = BM25IndexManager("storage/bm25")
    state.metadata_store = MetadataStore("storage/metadata")

    # 9. 解析器（PDF 五层回退 + SimpleDirectoryReader 兜底）
    from app.ingestion.parsers import ParserRegistry, PDFParser
    PDFParser.set_ocr_config(state.config.ocr.model_dump() if state.config.ocr.api_url else None)
    state.parser_registry = ParserRegistry()

    # 10. 文件加载器
    from app.ingestion.loader import FileLoader
    state.file_loader = FileLoader(state.config.ingestion.upload_dir)

    # 11. 摄取管线
    from app.ingestion.pipeline import IngestionPipeline
    state.ingestion_pipeline = IngestionPipeline(
        parser_registry=state.parser_registry,
        chunking_service=state.chunking_service,
        embedding_service=state.embedding_service,
        vector_store=state.vector_store,
        bm25_index=state.bm25_index,
        metadata_store=state.metadata_store,
        chunking_config=state.config.chunking,
        embedding_config=state.config.embedding,
    )

    # 12. 查询改写
    from app.core.rewrite import QueryRewriteService
    state.rewrite_service = QueryRewriteService(state.llm_client, state.config.query_rewrite)

    # 13. 意图路由（自动注册已存在的知识库）
    from app.core.intent import IntentRouter
    state.intent_router = IntentRouter(state.embedding_service)
    for kb in state.metadata_store.list_kbs():
        name = kb.get("name", "")
        desc = kb.get("description", name)
        state.intent_router.register_kb(name, desc)
    logger.info("意图路由器: %d 个知识库已注册", len(state.metadata_store.list_kbs()))

    # 14. 检索组件
    from app.core.retrieval.rerank import CrossEncoderReranker
    from app.core.retrieval.engine import RetrievalEngine

    if state.config.reranker.model_name:
        state.reranker = CrossEncoderReranker(
            state.config.reranker.model_name, state.config.reranker.device,
        )

    state.retrieval_engine = RetrievalEngine(
        vector_store=state.vector_store,
        embedding_service=state.embedding_service,
        bm25_index=state.bm25_index if state.config.keyword.enabled else None,
        reranker=state.reranker,
        top_k=state.config.vector.default_top_k,
        vector_multiplier=state.config.vector.candidate_multiplier,
        bm25_multiplier=state.config.keyword.top_k_multiplier,
        rrf_k=state.config.fusion.rrf_k,
        candidate_limit=state.config.fusion.candidate_limit,
    )
    logger.info("检索引擎: 向量%s BM25, reranker=%s",
                "+" if state.config.keyword.enabled else "", state.reranker is not None)

    # 15. 记忆服务（LangChain）
    from app.core.memory import ConversationMemoryService
    state.memory_service = ConversationMemoryService(
        state.llm_client, state.config.memory, "storage/conversations",
    )

    # 16. Prompt 服务
    from app.core.prompt import RAGPromptService, PromptTemplateLoader
    template_loader = PromptTemplateLoader("templates")
    state.prompt_service = RAGPromptService(template_loader)

    # 17. 聊天管线
    from app.core.pipeline import StreamChatPipeline
    state.chat_pipeline = StreamChatPipeline(
        llm=state.llm_client,
        rewrite=state.rewrite_service,
        intent_router=state.intent_router,
        retrieval=state.retrieval_engine,
        memory=state.memory_service,
        prompt=state.prompt_service,
    )

    # 18. API 路由器
    from app.api import chat, ingestion, knowledge, conversations
    chat.init(state.chat_pipeline, memory=state.memory_service)
    ingestion.init(state.ingestion_pipeline, state.file_loader)
    knowledge.init(state.ingestion_pipeline, state.metadata_store, vector_store=state.vector_store)
    conversations.init(state.memory_service)

    logger.info("=" * 60)
    logger.info("启动完成 —— 已准备好服务!")
    logger.info("=" * 60)

    yield
    logger.info("正在关闭 RAGent-Python...")


app = FastAPI(
    title="RAGent-Python",
    description="Python RAG 智能问答系统",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api import chat, ingestion, knowledge, conversations as conv_api
app.include_router(chat.router)
app.include_router(ingestion.router)
app.include_router(knowledge.router)
app.include_router(conv_api.router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "llm_ready": state.llm_client is not None,
        "embedding_ready": state.embedding_service is not None,
        "chroma_ready": state.chroma_client is not None,
        "bm25_ready": state.bm25_index is not None,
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
