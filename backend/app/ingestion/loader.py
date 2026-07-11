"""文件加载器 —— 处理文件上传和本地文件访问

简化自 Java 的 S3Fetcher / LocalFileFetcher / HttpUrlFetcher
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from fastapi import UploadFile

logger = logging.getLogger(__name__)


class FileLoader:
    """处理文件上传和本地文件访问

    对应 Java 的 ingestion/strategy/fetcher/（简化版 —— 仅本地 + 上传）
    """

    def __init__(self, upload_dir: str):
        """初始化文件加载器"""
        self._upload_dir = Path(upload_dir)
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, file: UploadFile, content: bytes | None = None,
                          kb_name: str = "") -> tuple[str, str]:
        """保存上传的文件到按知识库分组的子目录

        目录结构: {upload_dir}/{sanitized_kb}/{uuid}_{original_name}

        返回:
            (文件路径, 原始文件名) 的元组
        """
        fname = file.filename or "unknown"
        ext = os.path.splitext(fname)[1].lower()
        unique_prefix = uuid.uuid4().hex[:12]

        # 按知识库分目录
        if kb_name:
            safe_kb = "".join(c if c.isalnum() or c in "._- " else "_" for c in kb_name).strip()
            safe_kb = safe_kb or "default"
            target_dir = self._upload_dir / safe_kb
        else:
            target_dir = self._upload_dir

        target_dir.mkdir(parents=True, exist_ok=True)
        # 保留原始文件名以便识别: {uuid_prefix}_{original_name}
        safe_fname = "".join(c if c.isalnum() or c in "._- " else "_" for c in fname)
        file_path = str(target_dir / f"{unique_prefix}_{safe_fname}")

        if content is None:
            content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        logger.info("已保存上传: %s → %s (%d 字节)", fname, file_path, len(content))
        return file_path, fname

    def get_local_path(self, file_path: str) -> str:
        """解析本地文件路径（绝对路径或相对于 upload_dir）"""
        p = Path(file_path)
        if p.is_absolute():
            return str(p)
        return str(self._upload_dir / file_path)

    def cleanup(self, file_path: str) -> None:
        """处理完成后删除文件"""
        try:
            Path(file_path).unlink(missing_ok=True)
        except Exception as e:
            logger.warning("清理文件 %s 失败: %s", file_path, e)

    def get_size(self, file_path: str) -> int:
        """获取文件大小（字节）"""
        return Path(file_path).stat().st_size
