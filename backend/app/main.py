"""FastAPI 应用入口点 —— 对应 Java 的 RagentApplication + Bootstrap

组装所有组件:
    - LLMClient（DeepSeek API）
    - EmbeddingService（BGE-M3 本地）
    - ChromaVectorStore
    - 所有分块策略
    - IngestionPipeline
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


# ==================== 全局状态 ====================


class AppState:
    """应用全局单例 —— 启动时通过依赖注入组装"""

    def __init__(self):
        self.config: Config | None = None
        self.chroma_client: chromadb.ClientAPI | None = None
        self.llm_client: "LLMClient | None" = None
        self.embedding_service: "EmbeddingService | None" = None
        self.vector_store: "ChromaVectorStore | None" = None
        self.bm25_index: "BM25IndexManager | None" = None
        self.metadata_store: "MetadataStore | None" = None
        self.parser_registry: "ParserRegistry | None" = None
        self.chunking_factory: "ChunkingStrategyFactory | None" = None
        self.block_dispatcher: "BlockAwareChunkerDispatcher | None" = None
        self.chunking_service: "StructuredChunkingService | None" = None
        self.file_loader: "FileLoader | None" = None
        self.ingestion_pipeline: "IngestionPipeline | None" = None
        self.rewrite_service: "QueryRewriteService | None" = None
        self.intent_router: "IntentRouter | None" = None
        self.reranker: "CrossEncoderReranker | None" = None
        self.fusion: "RRFFusion | None" = None
        self.retrieval_engine: "RetrievalEngine | None" = None
        self.memory_service: "ConversationMemoryService | None" = None
        self.prompt_service: "RAGPromptService | None" = None
        self.chat_pipeline: "StreamChatPipeline | None" = None


state = AppState()


# ==================== 生命周期 ====================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动：组装所有组件。关闭：清理资源"""
    # ── 启动 ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("RAGent-Python 正在启动...")
    logger.info("=" * 60)

    # 1. 加载配置
    cfg_path = Path("config.yaml")
    state.config = Config.from_yaml(str(cfg_path))
    state.config.resolve_paths()
    logger.info("已加载配置: %s", cfg_path.resolve())

    # 2. 确保存储目录存在
    for d in [
        state.config.chromadb.persist_dir,
        state.config.ingestion.upload_dir,
        "storage/bm25",
        "storage",
    ]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # 3. ChromaDB
    state.chroma_client = chromadb.PersistentClient(
        path=state.config.chromadb.persist_dir,
    )
    logger.info("ChromaDB 已初始化: %s", state.config.chromadb.persist_dir)

    # 4. 核心 AI 服务
    from app.core.llm import LLMClient
    state.llm_client = LLMClient(state.config.deepseek)
    logger.info("LLM: %s @ %s", state.config.deepseek.chat_model, state.config.deepseek.base_url)

    from app.core.embedding import EmbeddingService
    state.embedding_service = EmbeddingService(state.config.embedding)
    logger.info("嵌入模型: %s (维度=%d, 设备=%s)",
                state.config.embedding.model_name,
                state.config.embedding.dimension,
                state.config.embedding.device)

    # 5. 向量存储
    from app.core.vector_store import ChromaVectorStore
    state.vector_store = ChromaVectorStore(
        state.config.chromadb,
        state.embedding_service,
        state.chroma_client,
    )

    # 6. 分块
    from app.core.chunking.base import ChunkingStrategyFactory
    from app.core.chunking.fixed_size import FixedSizeTextChunker
    from app.core.chunking.structure_aware import StructureAwareTextChunker
    from app.core.chunking.block_aware import BlockAwareChunkerDispatcher, BlockChunkConfig

    state.chunking_factory = ChunkingStrategyFactory()
    state.chunking_factory.register(FixedSizeTextChunker())
    state.chunking_factory.register(StructureAwareTextChunker())
    logger.info("已注册分块策略: %s", state.chunking_factory.list_modes())

    bc_cfg = state.config.chunking.block_aware
    state.block_dispatcher = BlockAwareChunkerDispatcher(
        BlockChunkConfig(
            max_chars=bc_cfg.max_chars,
            overlap_chars=bc_cfg.overlap,
            rows_per_chunk=bc_cfg.rows_per_chunk,
            max_list_items=bc_cfg.max_list_items,
            list_items_per_chunk=bc_cfg.list_items_per_chunk,
        ),
    )

    from app.core.chunking.service import StructuredChunkingService
    state.chunking_service = StructuredChunkingService(
        state.chunking_factory,
        state.block_dispatcher,
    )

    # 7. 摄取数据存储
    from app.ingestion.pipeline import BM25IndexManager, MetadataStore
    state.bm25_index = BM25IndexManager("storage/bm25")
    state.metadata_store = MetadataStore("storage/metadata")

    # 8. 解析器注册表
    from app.ingestion.parsers import ParserRegistry, LlamaIndexParser

    # 传递 OCR 配置给解析器
    LlamaIndexParser.set_ocr_config(
        state.config.ocr.model_dump() if state.config.ocr.api_url else None
    )

    state.parser_registry = ParserRegistry()
    logger.info("已注册解析器: %s", list(state.parser_registry._parsers.keys()))

    # 9. 文件加载器
    from app.ingestion.loader import FileLoader
    state.file_loader = FileLoader(state.config.ingestion.upload_dir)

    # 10. 摄取管线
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

    # 11. 查询改写
    from app.core.rewrite import QueryRewriteService
    state.rewrite_service = QueryRewriteService(
        state.llm_client,
        state.config.query_rewrite,
    )

    # 12. 意图路由器
    from app.core.intent import IntentRouter
    state.intent_router = IntentRouter(state.embedding_service)
    # 自动注册已存在的知识库
    for kb in state.metadata_store.list_kbs():
        name = kb.get("name", "")
        desc = kb.get("description", name)
        state.intent_router.register_kb(name, desc)
    logger.info("意图路由器: 已注册 %d 个知识库", len(state.metadata_store.list_kbs()))

    # 13. 检索组件
    from app.core.retrieval.channels import VectorSearchChannel, KeywordSearchChannel
    from app.core.retrieval.fusion import RRFFusion
    from app.core.retrieval.rerank import CrossEncoderReranker
    from app.core.retrieval.engine import RetrievalEngine

    vector_channel = VectorSearchChannel(
        state.vector_store,
        state.embedding_service,
        multiplier=state.config.vector.candidate_multiplier,
    )
    keyword_channel = KeywordSearchChannel(
        state.bm25_index,
        multiplier=state.config.keyword.top_k_multiplier,
    )

    channels = [vector_channel]
    if state.config.keyword.enabled:
        channels.append(keyword_channel)

    state.fusion = RRFFusion(
        rrf_k=state.config.fusion.rrf_k,
        candidate_limit=state.config.fusion.candidate_limit,
    )

    if state.config.reranker.model_name:
        state.reranker = CrossEncoderReranker(
            state.config.reranker.model_name,
            state.config.reranker.device,
        )

    state.retrieval_engine = RetrievalEngine(
        channels=channels,
        fusion=state.fusion,
        reranker=state.reranker,
        top_k=state.config.vector.default_top_k,
    )
    logger.info("检索引擎: %d 个通道, 重排序器=%s",
                len(channels), state.reranker is not None)

    # 14. 记忆服务
    from app.core.memory import ConversationMemoryService
    state.memory_service = ConversationMemoryService(
        state.llm_client,
        state.config.memory,
        "storage/conversations",
    )

    # 15. Prompt 服务
    from app.core.prompt import RAGPromptService, PromptTemplateLoader
    template_loader = PromptTemplateLoader("templates")
    state.prompt_service = RAGPromptService(template_loader)

    # 16. 链路追踪
    from app.core.tracer import TraceManager
    state.tracer = TraceManager("storage/traces")

    # 17. 聊天管线
    from app.core.pipeline import StreamChatPipeline
    state.chat_pipeline = StreamChatPipeline(
        llm=state.llm_client,
        rewrite=state.rewrite_service,
        intent_router=state.intent_router,
        retrieval=state.retrieval_engine,
        memory=state.memory_service,
        prompt=state.prompt_service,
        tracer=state.tracer,
    )

    # 18. 组装 API 路由器
    from app.api import chat, ingestion, knowledge, conversations, traces
    chat.init(state.chat_pipeline, memory=state.memory_service)
    ingestion.init(state.ingestion_pipeline, state.file_loader)
    knowledge.init(state.ingestion_pipeline, state.metadata_store, vector_store=state.vector_store)
    conversations.init(state.memory_service)
    traces.init(state.tracer)

    logger.info("=" * 60)
    logger.info("启动完成 —— 已准备好服务!")
    logger.info("=" * 60)

    yield

    # ── 关闭 ─────────────────────────────────────────────────
    logger.info("正在关闭 RAGent-Python...")


# ==================== FastAPI 应用 ====================


app = FastAPI(
    title="RAGent-Python",
    description="Python RAG 智能体 —— Java ragent 项目的轻量级移植",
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

# 注册路由器
from app.api import chat, ingestion, knowledge, conversations as conv_api, traces as traces_api
app.include_router(chat.router)
app.include_router(ingestion.router)
app.include_router(knowledge.router)
app.include_router(conv_api.router)
app.include_router(traces_api.router)


# ==================== 健康检查 ====================


@app.get("/health")
async def health():
    """健康检查端点"""
    return {
        "status": "ok",
        "llm_ready": state.llm_client is not None,
        "embedding_ready": state.embedding_service is not None,
        "chroma_ready": state.chroma_client is not None,
        "bm25_ready": state.bm25_index is not None,
        "pipeline_ready": state.chat_pipeline is not None,
    }


# ==================== 入口点 ====================


def main():
    """主函数：启动 uvicorn 服务器"""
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
