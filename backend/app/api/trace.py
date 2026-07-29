"""链���追踪 API

GET  /api/traces            → 追踪列表（按日期筛选、分页）
GET  /api/traces/{trace_id} → 追踪详情（含完整节点树）
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from app.core.trace import TraceStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["traces"])

_trace_store: TraceStore | None = None


def init(trace_store: TraceStore) -> None:
    """初始化 Trace API 的依赖"""
    global _trace_store
    _trace_store = trace_store


@router.get("/traces")
async def list_traces(
    date: str | None = Query(None, description="按日期筛选，格式 YYYY-MM-DD"),
    limit: int = Query(50, ge=1, le=200, description="每页条数"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取追踪记录列表"""
    if not _trace_store:
        raise HTTPException(status_code=503, detail="Trace 服务未初始化")

    items, total = _trace_store.list(date=date, limit=limit, offset=offset)
    return {
        "success": True,
        "data": {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        },
    }


@router.get("/traces/{trace_id}")
async def get_trace(trace_id: str):
    """获取单条追踪记录详情（含完整节点树）"""
    if not _trace_store:
        raise HTTPException(status_code=503, detail="Trace 服务未初始化")

    data = _trace_store.get(trace_id)
    if not data:
        raise HTTPException(status_code=404, detail="追踪记录不存在")

    return {"success": True, "data": data}
