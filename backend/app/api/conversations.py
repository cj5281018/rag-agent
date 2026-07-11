"""会话管理 API —— 对应 Java 的 ConversationController

端点:
    GET    /api/conversations       — 列出所有会话
    POST   /api/conversations       — 创建新会话
    GET    /api/conversations/{id}  — 获取会话详情
    PUT    /api/conversations/{id}  — 重命名会话
    DELETE /api/conversations/{id}  — 删除会话
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.memory import ConversationMemoryService
from app.models.schemas import ApiResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

_memory: ConversationMemoryService | None = None


def init(memory: ConversationMemoryService) -> None:
    global _memory
    _memory = memory


class CreateConversationRequest(BaseModel):
    title: str = ""


class RenameConversationRequest(BaseModel):
    title: str


@router.get("", response_model=ApiResponse)
async def list_conversations() -> Any:
    """列出所有会话"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    convs = _memory.list_conversations()
    return ApiResponse(success=True, data=convs)


@router.post("", response_model=ApiResponse)
async def create_conversation(req: CreateConversationRequest) -> Any:
    """创建新会话"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    conv_id = _memory.create_conversation(title=req.title)
    conv = _memory.get_conversation(conv_id)
    return ApiResponse(success=True, data=conv)


@router.get("/{conv_id}", response_model=ApiResponse)
async def get_conversation(conv_id: str) -> Any:
    """获取单个会话详情"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    conv = _memory.get_conversation(conv_id)
    if not conv:
        return ApiResponse(success=False, message="会话不存在")
    return ApiResponse(success=True, data=conv)


@router.put("/{conv_id}", response_model=ApiResponse)
async def rename_conversation(conv_id: str, req: RenameConversationRequest) -> Any:
    """重命名会话"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    ok = _memory.rename_conversation(conv_id, req.title)
    if not ok:
        return ApiResponse(success=False, message="会话不存在")
    return ApiResponse(success=True, data=_memory.get_conversation(conv_id))


@router.get("/{conv_id}/messages", response_model=ApiResponse)
async def get_conversation_messages(conv_id: str) -> Any:
    """获取会话的消息历史"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    msgs = _memory.get_history_messages(conv_id)
    return ApiResponse(success=True, data=[
        {"role": m.role.value, "content": m.content}
        for m in msgs
    ])


@router.delete("/{conv_id}", response_model=ApiResponse)
async def delete_conversation(conv_id: str) -> Any:
    """删除会话"""
    if not _memory:
        return ApiResponse(success=False, message="服务未初始化")
    _memory.delete_conversation(conv_id)
    return ApiResponse(success=True, message="已删除")
