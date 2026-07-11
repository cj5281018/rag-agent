"""文档摄取 API —— 对应 Java 的 IngestionPipelineController + KnowledgeDocumentController

端点:
    POST   /api/ingestion/upload      — 上传文件并摄取到知识库（含 MD5 去重）
    DELETE /api/ingestion/doc         — 删除知识库中的文档（按 doc_id）
    GET    /api/ingestion/doc/{doc_id}/content — 获取文件内容（用于预览）
"""

from __future__ import annotations

import hashlib
import logging
import os
import mimetypes
from typing import Any

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response

from app.ingestion.loader import FileLoader
from app.ingestion.pipeline import IngestionPipeline
from app.models.schemas import ApiResponse, IngestionResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ingestion", tags=["ingestion"])

_pipeline: IngestionPipeline | None = None
_loader: FileLoader | None = None


def init(pipeline: IngestionPipeline, loader: FileLoader) -> None:
    """初始化摄取 API 的依赖"""
    global _pipeline, _loader
    _pipeline = pipeline
    _loader = loader


@router.post("/upload", response_model=ApiResponse)
async def upload_document(
    file: UploadFile = File(...),
    kb_name: str = Form(...),
    chunk_mode: str = Form(""),
) -> Any:
    """上传文档并摄取到知识库（带 MD5 内容去重）

    如果同一知识库中已存在内容完全相同的文件，将跳过并返回提示。
    """
    if not _pipeline or not _loader:
        return ApiResponse(success=False, message="摄取服务未初始化")

    if not file.filename:
        return ApiResponse(success=False, message="未提供文件")

    try:
        # 读取文件内容并计算 MD5
        content = await file.read()
        content_hash = hashlib.md5(content).hexdigest()

        # 检查是否已存在相同内容的文档
        existing = _pipeline.find_document_by_hash(kb_name, content_hash)
        if existing:
            return ApiResponse(
                success=False,
                message=f"文档 '{existing.get('original_name', '')}' 已存在（内容重复），跳过上传",
            )

        # 保存上传（按知识库分目录）
        file_path, original_name = await _loader.save_upload(file, content, kb_name=kb_name)

        # 运行管线（传入 content_hash）
        result = await _pipeline.ingest(
            file_path=file_path,
            kb_name=kb_name,
            original_name=original_name,
            chunk_mode=chunk_mode or None,
            content_hash=content_hash,
        )

        return ApiResponse(
            success=True,
            message=f"已摄取 {result.chunk_count} 个块",
            data=result.model_dump(),
        )

    except ValueError as e:
        return ApiResponse(success=False, message=str(e))
    except Exception as e:
        logger.exception("摄取失败")
        return ApiResponse(success=False, message=f"摄取失败: {e}")


@router.get("/doc/{doc_id}/content")
async def get_document_content(doc_id: str) -> Any:
    """获取文件内容（用于在线预览）

    返回文件本身，MIME 类型根据扩展名自动识别。
    支持 PDF、图片、Markdown、TXT、CSV、Excel 等格式。
    """
    if not _pipeline or not _loader:
        return ApiResponse(success=False, message="服务未初始化")

    try:
        # 从元数据查找文档
        doc = _pipeline.get_document_by_id(doc_id)
        if not doc:
            return ApiResponse(success=False, message="文档不存在")

        file_path = doc.get("file_path", "")
        if not os.path.exists(file_path):
            return ApiResponse(success=False, message="文件不存在（可能已被删除）")

        # 确定 MIME 类型
        content_type, _ = mimetypes.guess_type(file_path)
        if not content_type:
            ext = os.path.splitext(file_path)[1].lower()
            mime_map = {
                ".pdf": "application/pdf",
                ".md": "text/markdown; charset=utf-8",
                ".markdown": "text/markdown; charset=utf-8",
                ".txt": "text/plain; charset=utf-8",
                ".text": "text/plain; charset=utf-8",
                ".csv": "text/csv; charset=utf-8",
                ".html": "text/html; charset=utf-8",
                ".htm": "text/html; charset=utf-8",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".svg": "image/svg+xml",
                ".json": "application/json",
                ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ".xls": "application/vnd.ms-excel",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            }
            content_type = mime_map.get(ext, "application/octet-stream")

        original_name = doc.get("original_name", os.path.basename(file_path))
        return FileResponse(
            path=file_path,
            media_type=content_type,
            filename=original_name,
            headers={
                "Content-Disposition": f'inline; filename="{original_name}"',
                "Cache-Control": "public, max-age=3600",
            },
        )
    except Exception as e:
        logger.exception("获取文件内容失败")
        return ApiResponse(success=False, message=str(e))


@router.delete("/doc", response_model=ApiResponse)
async def delete_document(
    kb_name: str = Query(..., description="知识库名称"),
    doc_id: str = Query(..., description="文档 ID"),
) -> Any:
    """删除知识库中的指定文档及其所有分块"""
    if not _pipeline:
        return ApiResponse(success=False, message="服务未初始化")

    try:
        _pipeline.delete_document(kb_name, doc_id)
        return ApiResponse(success=True, message=f"已删除文档 {doc_id}")
    except Exception as e:
        logger.exception("删除文档失败")
        return ApiResponse(success=False, message=str(e))
