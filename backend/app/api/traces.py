"""链路追踪 API —— 对应 Java 的 RagTraceController

端点:
    GET /api/traces/runs                  — 分页列表（支持筛选）
    GET /api/traces/runs/{traceId}        — 运行详情（含 nodes）
    GET /api/traces/runs/{traceId}/nodes  — 节点列表
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Query

from app.core.tracer import TraceManager
from app.models.schemas import ApiResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/traces", tags=["traces"])

_tracer: TraceManager | None = None


def init(tracer: TraceManager) -> None:
    global _tracer
    _tracer = tracer


@router.get("/runs", response_model=ApiResponse)
async def list_runs(
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=100),
    trace_name: str = Query(""),
    conversation_id: str = Query(""),
    status: str = Query(""),
) -> Any:
    """分页列出追踪运行记录"""
    if not _tracer:
        return ApiResponse(success=False, message="服务未初始化")
    data = _tracer.list_runs(
        page=page, size=size,
        trace_name=trace_name, conversation_id=conversation_id, status=status,
    )
    return ApiResponse(success=True, data=data)


@router.get("/runs/{trace_id}", response_model=ApiResponse)
async def get_run_detail(trace_id: str) -> Any:
    """获取某次运行的详情（含所有节点）"""
    if not _tracer:
        return ApiResponse(success=False, message="服务未初始化")
    detail = _tracer.get_run(trace_id)
    if not detail:
        return ApiResponse(success=False, message="追踪记录不存在")
    return ApiResponse(success=True, data=detail)


@router.get("/runs/{trace_id}/nodes", response_model=ApiResponse)
async def get_run_nodes(trace_id: str) -> Any:
    """获取某次运行的所有节点"""
    if not _tracer:
        return ApiResponse(success=False, message="服务未初始化")
    nodes = _tracer.get_nodes(trace_id)
    return ApiResponse(success=True, data=nodes)
