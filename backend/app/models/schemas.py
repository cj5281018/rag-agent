"""API 层的 Pydantic 模型 —— 对应 Java 的框架约定 + RAG DTO

Java 来源:
    - framework/convention/ChatMessage.java, ChatRequest.java, RetrievedChunk.java, Result.java
    - rag/dto/ (RewriteResult, SubQuestionIntent, RetrievalContext, IntentGroup, 等)
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ==================== 聊天模型 ====================


class MessageRole(str, Enum):
    """消息角色枚举"""
    SYSTEM = "system"           # 系统消息
    USER = "user"               # 用户消息
    ASSISTANT = "assistant"     # 助手消息


class ChatMessage(BaseModel):
    """聊天消息 —— 对应 Java ChatMessage"""
    role: MessageRole                                                    # 角色
    content: str                                                         # 内容
    thinking_content: str | None = None                                  # 思考过程（用于显示）

    @classmethod
    def system(cls, content: str) -> "ChatMessage":
        """快速创建系统消息"""
        return cls(role=MessageRole.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "ChatMessage":
        """快速创建用户消息"""
        return cls(role=MessageRole.USER, content=content)

    @classmethod
    def assistant(cls, content: str) -> "ChatMessage":
        """快速创建助手消息"""
        return cls(role=MessageRole.ASSISTANT, content=content)


class ChatRequest(BaseModel):
    """聊天请求 —— 对应 Java ChatRequest"""
    messages: list[ChatMessage]                                          # 消息列表
    temperature: float = 0.0                                             # 生成温度
    top_p: float | None = 1.0                                           # top-p 采样
    max_tokens: int | None = None                                        # 最大生成 token 数
    thinking: bool = False                                               # 是否启用思考过程
    stream: bool = True                                                  # 是否流式输出


# ==================== 检索模型 ====================


class RetrievedChunk(BaseModel):
    """检索结果块 —— 对应 Java RetrievedChunk"""
    id: str = ""                                                         # 块 ID
    text: str = ""                                                       # 文本内容
    score: float = 0.0                                                   # 相关性分数
    metadata: dict[str, Any] = Field(default_factory=dict)               # 元数据
    kb_name: str = ""                                                    # 知识库名称
    doc_id: str = ""                                                     # 文档 ID


class RewriteResult(BaseModel):
    """查询改写结果 —— 对应 Java RewriteResult"""
    rewritten_question: str = ""                                         # 改写后的问题
    sub_questions: list[str] = Field(default_factory=list)               # 拆分的子问题列表


class SubQuestionIntent(BaseModel):
    """子问题意图 —— 对应 Java SubQuestionIntent"""
    sub_question: str = ""                                               # 子问题
    target_kbs: list[str] = Field(default_factory=list)                  # 目标知识库列表
    score: float = 0.0                                                   # 匹配分数


class IntentGroup(BaseModel):
    """意图分组（简化版，不含 MCP/System 拆分）"""
    kb_intents: list[str] = Field(default_factory=list)                  # 知识库意图列表


class RetrievalContext(BaseModel):
    """检索上下文 —— 对应 Java RetrievalContext"""
    kb_context: str = ""                                                 # 格式化的知识库上下文文本
    intent_chunks: dict[str, list[RetrievedChunk]] = Field(default_factory=dict)  # 按意图分组的块
    target_kbs: list[str] = Field(default_factory=list)                  # 检索的目标知识库

    def is_empty(self) -> bool:
        """判断检索结果是否为空"""
        return not self.kb_context.strip()


# ==================== 知识库模型 ====================


class KnowledgeBase(BaseModel):
    """知识库"""
    id: str = ""
    name: str = ""                                                       # 名称
    description: str = ""                                                # 描述
    collection: str = ""                                                 # Collection 名称
    owner: str = ""                                                      # 负责人
    chunk_count: int = 0                                                 # 块数量
    document_count: int = 0                                              # 文档数量
    created_at: str = ""                                                 # 创建时间
    updated_at: str = ""                                                 # 修改时间


class ChunkVO(BaseModel):
    """块视图对象（用于列表展示）"""
    chunk_id: str = ""
    content: str = ""
    block_type: str = ""
    score: float = 0.0
    doc_id: str = ""
    kb_name: str = ""


# ==================== 摄取模型 ====================


class IngestionResult(BaseModel):
    """文档摄取结果"""
    chunk_count: int = 0                                                 # 生成的块数量
    doc_id: str = ""                                                     # 文档 ID
    kb_name: str = ""                                                    # 知识库名称
    status: str = "ok"                                                   # 状态


# ==================== 评估模型 ====================


class EvalResponse(BaseModel):
    """检索评估响应"""
    retrieved_chunk_ids: list[str] = Field(default_factory=list)         # 检索到的块 ID
    retrieved_contexts: list[str] = Field(default_factory=list)          # 检索到的文本内容
    kb_names: list[str] = Field(default_factory=list)                    # 搜索的知识库
    sub_intents: list[str] = Field(default_factory=list)                 # 生成的子问题
    latency_ms: float = 0.0                                              # 检索耗时（毫秒）


# ==================== 通用 API 响应 ====================


class ApiResponse(BaseModel):
    """通用 API 响应 —— 对应 Java Result<T>"""
    success: bool = True                                                 # 是否成功
    message: str = ""                                                    # 消息
    data: Any = None                                                     # 数据
