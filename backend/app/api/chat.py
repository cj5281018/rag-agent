"""聊天 API —— 对应 Java 的 RAGChatController

用于 RAG 增强对话的 SSE 流式端点。
POST /api/chat —— 使用服务器推送事件（SSE）的流式响应
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.pipeline import SSECallback, StreamChatContext, StreamChatPipeline
from app.core.memory import ConversationMemoryService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])

_pipeline: StreamChatPipeline | None = None
_memory: ConversationMemoryService | None = None


def init(pipeline: StreamChatPipeline, memory: ConversationMemoryService | None = None) -> None:
    """初始化聊天 API 的依赖"""
    global _pipeline, _memory
    _pipeline = pipeline
    _memory = memory


class ChatRequest(BaseModel):
    """聊天请求体"""
    question: str                                                          # 用户问题
    conversation_id: str = ""                                              # 对话 ID
    kb_names: list[str] | None = None                                     # 指定知识库
    stream: bool = True                                                    # 是否流式


class ChatResponse(BaseModel):
    """非流式聊天响应"""
    answer: str = ""                                                       # 回答内容
    conversation_id: str = ""                                              # 对话 ID
    sources: list[dict] = []                                               # 来源列表
    title: str = ""                                                        # 会话标题


@router.post("/chat")
async def chat(request: ChatRequest):
    """SSE 流式聊天端点

    对应 Java 的 RAGChatController.chat()（SSE StreamingResponse）
    """
    if not _pipeline:
        return {"error": "管线未初始化"}

    if not request.stream:
        return await _chat_non_streaming(request)

    return StreamingResponse(
        _chat_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _chat_stream(request: ChatRequest):
    """生成 SSE 事件用于流式聊天（含标题生成）"""
    queue: asyncio.Queue = asyncio.Queue()
    callback = SSECallback(queue)

    real_conv_id = request.conversation_id or str(uuid.uuid4())

    ctx = StreamChatContext(
        question=request.question,
        conversation_id=real_conv_id,
        callback=callback,
        kb_names=request.kb_names,
    )

    # 后台运行管线
    task = asyncio.create_task(_pipeline.execute(ctx))

    title = None
    try:
        while True:
            try:
                event_data = await asyncio.wait_for(queue.get(), timeout=120.0)
                parsed = json.loads(event_data)

                # 遇到 pipeline 的 done 就停止消费，我们自己发最终 done
                if parsed.get("type") == "done":
                    break

                yield f"data: {event_data}\n\n"

            except asyncio.TimeoutError:
                yield "data: {\"type\": \"error\", \"content\": \"响应超时\"}\n\n"
                break
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    # 生成标题（如果对话还没有标题）
    needs_title = not request.conversation_id or not (_memory and _memory.get_conversation(real_conv_id) and _memory.get_conversation(real_conv_id).get("title"))
    if needs_title and _memory:
        title = await _memory.generate_title(request.question)
        if title:
            _memory.rename_conversation(real_conv_id, title)
            yield f"data: {json.dumps({'type': 'title', 'conversation_id': real_conv_id, 'title': title})}\n\n"
        # 确保对话已创建
        conv = _memory.get_conversation(real_conv_id)
        if not conv:
            _memory.create_conversation(title or request.question[:20])

    # 最终 done 事件携带元数据
    yield f"data: {json.dumps({'type': 'done', 'conversation_id': real_conv_id, 'title': title or ''})}\n\n"


async def _chat_non_streaming(request: ChatRequest) -> dict:
    """非流式模式：收集所有 token 并作为一次响应返回"""
    queue: asyncio.Queue = asyncio.Queue()
    callback = SSECallback(queue)

    real_conv_id = request.conversation_id or str(uuid.uuid4())

    ctx = StreamChatContext(
        question=request.question,
        conversation_id=real_conv_id,
        callback=callback,
        kb_names=request.kb_names,
    )

    task = asyncio.create_task(_pipeline.execute(ctx))

    answer_parts: list[str] = []
    sources: list[dict] = []
    title = ""

    try:
        while True:
            try:
                event_data = await asyncio.wait_for(queue.get(), timeout=60.0)
                parsed = json.loads(event_data)
                if parsed.get("type") == "text":
                    answer_parts.append(parsed["content"])
                elif parsed.get("type") == "sources":
                    sources = parsed.get("sources", [])
                elif parsed.get("type") == "done":
                    break
                elif parsed.get("type") == "error":
                    return {"error": parsed.get("content", "未知错误")}
            except asyncio.TimeoutError:
                break
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    # 生成标题（如果对话还没有标题）
    needs_title = not request.conversation_id or not (_memory and _memory.get_conversation(real_conv_id) and _memory.get_conversation(real_conv_id).get("title"))
    if needs_title and _memory:
        title = await _memory.generate_title(request.question)
        if title:
            _memory.rename_conversation(real_conv_id, title)
        conv = _memory.get_conversation(real_conv_id)
        if not conv:
            _memory.create_conversation(title or request.question[:20])

    return {
        "answer": "".join(answer_parts),
        "conversation_id": real_conv_id,
        "sources": sources,
        "title": title,
    }
