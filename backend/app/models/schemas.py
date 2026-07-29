"""API 层的 Pydantic 模型"""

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
    """聊天消息"""
    role: MessageRole                                                    # 角色
    content: str                                                         # 内容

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
    """聊天请求"""
    messages: list[ChatMessage]                                          # 消息列表
    temperature: float = 0.0                                             # 生成温度
    top_p: float | None = 1.0                                           # top-p 采样
    max_tokens: int | None = None                                        # 最大生成 token 数
    stream: bool = True                                                  # 是否流式输出


# ==================== 检索模型 ====================


class RetrievedChunk(BaseModel):
    """检索结果块"""
    id: str = ""                                                         # 块 ID
    text: str = ""                                                       # 文本内容
    score: float = 0.0                                                   # 相关性分数
    metadata: dict[str, Any] = Field(default_factory=dict)               # 元数据
    kb_name: str = ""                                                    # 知识库名称
    doc_id: str = ""                                                     # 文档 ID


class RewriteResult(BaseModel):
    """查询改写结果"""
    rewritten_question: str = ""                                         # 改写后的问题
    sub_questions: list[str] = Field(default_factory=list)               # 拆分的子问题列表


class RetrievalContext(BaseModel):
    """检索上下文"""
    kb_context: str = ""                                                 # 格式化的知识库上下文文本
    intent_chunks: dict[str, list[RetrievedChunk]] = Field(default_factory=dict)  # 按意图分组的块
    target_kbs: list[str] = Field(default_factory=list)                  # 检索的目标知识库
    trace_sub_nodes: list[dict] = Field(default_factory=list, exclude=True)  # 检索子步骤计时（仅内部使用，不序列化）






# ==================== 摄取模型 ====================


class IngestionResult(BaseModel):
    """文档摄取结果"""
    chunk_count: int = 0                                                 # 生成的块数量
    doc_id: str = ""                                                     # 文档 ID
    kb_name: str = ""                                                    # 知识库名称
    status: str = "ok"                                                   # 状态


# ==================== 通用 API 响应 ====================


class ApiResponse(BaseModel):
    """通用 API 响应"""
    success: bool = True                                                 # 是否成功
    message: str = ""                                                    # 消息
    data: Any = None                                                     # 数据
