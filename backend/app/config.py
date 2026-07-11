"""配置加载器 —— 对应 Java 的 RAGConfigProperties + AIModelProperties + RAGDefaultProperties"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class DeepSeekConfig(BaseModel):
    """DeepSeek API 配置"""
    api_key: str = ""                                  # API 密钥
    base_url: str = "https://api.deepseek.com"          # API 地址
    chat_model: str = "deepseek-chat"                   # 聊天模型名称
    max_tokens: int = 4096                              # 最大生成 token 数
    temperature: float = 0.0                            # 生成温度（越低越确定）


class EmbeddingConfig(BaseModel):
    """嵌入模型配置"""
    model_name: str = "BAAI/bge-m3"                     # 模型名称
    dimension: int = 1024                               # 向量维度
    device: str = "cpu"                                 # 运行设备（cpu 或 cuda）
    batch_size: int = 32                                # 批处理大小


class RerankerConfig(BaseModel):
    """重排序模型配置"""
    model_name: str = "BAAI/bge-reranker-v2-m3"         # 模型名称
    device: str = "cpu"                                 # 运行设备
    top_n: int = 5                                      # 返回前 N 条


class ChromaDBConfig(BaseModel):
    """ChromaDB 向量数据库配置"""
    persist_dir: str = "./storage/chroma"               # 数据持久化目录
    collection_prefix: str = "kb_"                      # 集合名称前缀


class VectorConfig(BaseModel):
    """向量检索配置"""
    default_top_k: int = 10                             # 默认返回条数
    candidate_multiplier: int = 3                       # 候选集倍数


class KeywordConfig(BaseModel):
    """关键词检索配置"""
    enabled: bool = True                                # 是否启用
    top_k_multiplier: int = 2                           # 返回条数倍数


class FusionConfig(BaseModel):
    """多通道融合配置"""
    strategy: Literal["rrf"] = "rrf"                    # 融合策略（固定为 RRF）
    rrf_k: int = 60                                     # RRF 常数
    candidate_limit: int = 30                           # 候选集上限


class FixedSizeChunkConfig(BaseModel):
    """固定大小分块配置"""
    chunk_size: int = 512                               # 每块字符数
    overlap: int = 64                                   # 重叠字符数


class StructureAwareChunkConfig(BaseModel):
    """结构感知分块配置"""
    target_chars: int = 1400                            # 目标字符数
    min_chars: int = 600                                # 最小字符数
    max_chars: int = 1800                               # 最大字符数
    overlap: int = 0                                    # 重叠字符数


class BlockAwareChunkConfig(BaseModel):
    """Block-Aware 智能分块配置"""
    max_chars: int = 512                                # 每块最大字符数
    overlap: int = 50                                   # 重叠字符数
    rows_per_chunk: int = 10                            # 每块表格行数
    max_list_items: int = 15                            # 列表最大项数
    list_items_per_chunk: int = 10                      # 每块列表项数


class ChunkingConfig(BaseModel):
    """分块策略配置"""
    default_mode: Literal["block_aware", "fixed_size", "structure_aware"] = "structure_aware"
    fixed_size: FixedSizeChunkConfig = FixedSizeChunkConfig()
    structure_aware: StructureAwareChunkConfig = StructureAwareChunkConfig()
    block_aware: BlockAwareChunkConfig = BlockAwareChunkConfig()


class QueryRewriteConfig(BaseModel):
    """查询改写配置"""
    enabled: bool = True                                # 是否启用


class MemoryConfig(BaseModel):
    """对话记忆配置"""
    max_turns: int = 20                                 # 最大保留轮次
    summary_enabled: bool = True                        # 是否启用摘要压缩
    summary_start_turns: int = 10                       # 开始压缩的轮次阈值
    summary_max_chars: int = 200                        # 摘要最大字符数


class IngestionConfig(BaseModel):
    """文档摄取配置"""
    upload_dir: str = "./storage/uploads"               # 上传目录
    allowed_extensions: list[str] = [                   # 允许的文件扩展名
        ".pdf", ".docx", ".md", ".txt", ".csv", ".xlsx"
    ]


class LoggingConfig(BaseModel):
    """日志配置"""
    level: str = "INFO"                                 # 日志级别


class ServerConfig(BaseModel):
    """服务配置"""
    host: str = "0.0.0.0"                               # 监听地址
    port: int = 8000                                    # 监听端口


class OCRConfig(BaseModel):
    """OCR 配置 — 外部 OCR API"""
    api_url: str = ""                                    # OCR API 端点
    api_token: str = ""                                  # API 鉴权 token
    model: str = ""                                      # 模型名称（如 PaddleOCR-VL-1.6）


class Config(BaseModel):
    """根配置 —— Python RAG 应用的单一配置源"""

    server: ServerConfig = ServerConfig()
    deepseek: DeepSeekConfig = DeepSeekConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    chromadb: ChromaDBConfig = ChromaDBConfig()
    vector: VectorConfig = VectorConfig()
    keyword: KeywordConfig = KeywordConfig()
    fusion: FusionConfig = FusionConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    query_rewrite: QueryRewriteConfig = QueryRewriteConfig()
    memory: MemoryConfig = MemoryConfig()
    ingestion: IngestionConfig = IngestionConfig()
    logging: LoggingConfig = LoggingConfig()
    ocr: OCRConfig = OCRConfig()

    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "Config":
        """从 YAML 文件加载配置，支持环境变量覆盖"""
        path = Path(path)
        if not path.exists():
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        # 解析 ${ENV_VAR} 占位符
        resolved = _resolve_env_vars(raw)
        return cls(**resolved)

    def resolve_paths(self, base_dir: str | None = None) -> None:
        """将相对路径解析为绝对路径"""
        base = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()

        def _resolve(p: str) -> str:
            return str(base / p) if not os.path.isabs(p) else p

        self.chromadb.persist_dir = _resolve(self.chromadb.persist_dir)
        self.ingestion.upload_dir = _resolve(self.ingestion.upload_dir)
        self.deepseek.api_key = self.deepseek.api_key or os.getenv("DEEPSEEK_API_KEY", "")


def _resolve_env_vars(obj):
    """递归解析字典/列表结构中的 ${VAR} 占位符"""
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    if isinstance(obj, str):
        import re
        def _replace(m):
            var = m.group(1)
            return os.getenv(var, m.group(0))
        return re.sub(r"\$\{(\w+)\}", _replace, obj)
    return obj
