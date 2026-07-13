"""知识库管理 API —— 对应 Java 的 KnowledgeBaseController + KnowledgeDocumentController

端点:
    POST   /api/knowledge-bases                          — 创建知识库
    GET    /api/knowledge-bases                           — 列出所有知识库
    DELETE /api/knowledge-bases/{name}                    — 删除知识库
    GET    /api/knowledge-bases/{name}/chunks             — 列出知识库中的块
    PUT    /api/knowledge-bases/{name}/chunks/{id}/toggle — 启用/禁用一个块
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.core.vector_store import ChromaVectorStore
from app.ingestion.pipeline import IngestionPipeline, MetadataStore
from app.models.schemas import ApiResponse, ChunkVO

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge-bases", tags=["knowledge"])

_pipeline: IngestionPipeline | None = None
_metadata: MetadataStore | None = None
_vector_store: ChromaVectorStore | None = None


def init(pipeline: IngestionPipeline, metadata: MetadataStore, vector_store: ChromaVectorStore | None = None) -> None:
    """初始化知识库 API 的依赖"""
    global _pipeline, _metadata, _vector_store
    _pipeline = pipeline
    _metadata = metadata
    _vector_store = vector_store


class CreateKBRequest(BaseModel):
    """创建知识库请求体"""
    name: str                                                    # 知识库名称
    description: str = ""                                        # 描述
    owner: str = ""                                              # 负责人


class UpdateKBRequest(BaseModel):
    """更新知识库请求体"""
    description: str | None = None                               # 描述
    owner: str | None = None                                     # 负责人


@router.post("", response_model=ApiResponse)
async def create_kb(request: CreateKBRequest) -> Any:
    """创建新的知识库"""
    if not _metadata:
        return ApiResponse(success=False, message="服务未初始化")

    try:
        entry = _metadata.create_kb(request.name, request.description)
        return ApiResponse(success=True, data=entry)
    except ValueError as e:
        return ApiResponse(success=False, message=str(e))


@router.get("", response_model=ApiResponse)
async def list_kbs() -> Any:
    """列出所有知识库"""
    if not _metadata:
        return ApiResponse(success=False, message="服务未初始化")

    kbs = _metadata.list_kbs()
    return ApiResponse(success=True, data=kbs)


@router.delete("/{kb_name}", response_model=ApiResponse)
async def delete_kb(kb_name: str) -> Any:
    """删除知识库及其所有数据"""
    if not _pipeline or not _metadata:
        return ApiResponse(success=False, message="服务未初始化")

    try:
        _pipeline.delete_kb(kb_name)
        return ApiResponse(success=True, message=f"已删除知识库 '{kb_name}'")
    except Exception as e:
        return ApiResponse(success=False, message=str(e))


@router.put("/{kb_name}", response_model=ApiResponse)
async def update_kb(kb_name: str, request: UpdateKBRequest) -> Any:
    """更新知识库属性（description、owner）"""
    if not _metadata:
        return ApiResponse(success=False, message="服务未初始化")

    kb = _metadata.get_kb(kb_name)
    if not kb:
        return ApiResponse(success=False, message=f"知识库 '{kb_name}' 未找到")

    updates = {}
    if request.description is not None:
        updates["description"] = request.description
    if request.owner is not None:
        updates["owner"] = request.owner

    if not updates:
        return ApiResponse(success=True, data=kb)

    updated = _metadata.update_kb(kb_name, **updates)
    return ApiResponse(success=True, data=updated)


@router.get("/{kb_name}/chunks", response_model=ApiResponse)
async def list_chunks(
    kb_name: str,
    limit: int = Query(50, description="每页数量"),
    offset: int = Query(0, description="偏移量"),
) -> Any:
    """列出知识库中的分块（从 ChromaDB 读取）"""
    if not _metadata:
        return ApiResponse(success=False, message="服务未初始化")

    kb = _metadata.get_kb(kb_name)
    if not kb:
        return ApiResponse(success=False, message=f"知识库 '{kb_name}' 未找到")

    docs = _metadata.get_documents(kb_name)
    chunks = []
    total = 0

    if _vector_store:
        try:
            chunks, total = _vector_store.list_chunks(kb_name, limit=limit, offset=offset)
        except Exception as e:
            logger.warning("列出分块失败: %s", e)

    return ApiResponse(success=True, data={
        "kb": kb,
        "documents": docs,
        "chunks": chunks,
        "total_chunks": total,
    })


@router.put("/{kb_name}/chunks/{chunk_id}/toggle", response_model=ApiResponse)
async def toggle_chunk(
    kb_name: str,
    chunk_id: str,
    enabled: bool = Query(..., description="启用或禁用"),
) -> Any:
    """启用/禁用一个分块"""
    if not _vector_store:
        return ApiResponse(success=False, message="服务未初始化")

    ok = _vector_store.toggle_chunk(kb_name, chunk_id, enabled)
    if ok:
        status = "启用" if enabled else "禁用"
        return ApiResponse(success=True, message=f"已{status}分块")
    return ApiResponse(success=False, message="操作失败")
