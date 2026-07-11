"""RAGent 知识库批量导入脚本"""
from __future__ import annotations
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE_URL = "http://localhost:8000"
SLEEP = 0.5  # 文件上传间隔（秒）

# ── 知识库定义 ──────────────────────────────────
KNOWLEDGE_BASES = [
    {
        "name": "hr-policies",
        "description": "企业人力资源与 IT 支持制度文档",
        "source_dir": "sources/java-samples/group",
        "ext": "md",
    },
    {
        "name": "tech-standards",
        "description": "技术安全规范文档",
        "source_dir": "sources/java-samples/biz",
        "ext": "md",
    },
    {
        "name": "fastapi-docs",
        "description": "FastAPI 官方中文文档",
        "source_dir": "sources/fastapi/docs/zh/docs",
        "ext": "md",
        "skip_prefix": "_",  # 跳过 _llm-test.md 这类文件
    },
]


def api_post(path: str, data: dict, files: dict = None) -> dict:
    """调用后端 API"""
    if files:
        # Multipart upload
        boundary = "----RAGENTBOUNDARY"
        body = b""
        for field_name, (filename, content) in files.items():
            body += f"--{boundary}\r\n".encode()
            body += f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
            body += b"Content-Type: application/octet-stream\r\n\r\n"
            body += content + b"\r\n"
        for key, value in data.items():
            body += f"--{boundary}\r\n".encode()
            body += f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode()
            body += f"{value}\r\n".encode()
        body += f"--{boundary}--\r\n".encode()

        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
    else:
        # JSON
        req = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def create_kb(name: str, description: str) -> bool:
    """创建知识库，返回是否成功"""
    print(f"\n[KB] Creating: {name}...", end=" ")
    result = api_post("/api/knowledge-bases", {"name": name, "description": description})
    if result.get("success"):
        print("OK")
        return True
    else:
        print(f"FAILED: {result.get('message', '')}")
        return False


def upload_file(filepath: str, kb_name: str) -> bool:
    """上传单个文件到知识库"""
    fpath = Path(filepath)
    fname = fpath.name
    print(f"  [UPLOAD] {fname}", end=" ")

    with open(fpath, "rb") as f:
        content = f.read()

    result = api_post(
        "/api/ingestion/upload",
        data={"kb_name": kb_name},
        files={"file": (fname, content)},
    )

    if result.get("success"):
        msg = result.get("message", "OK")
        print(f"-> {msg}")
        return True
    else:
        print(f"-> FAIL: {result.get('message', '')}")
        return False


def batch_upload(source_dir: str, kb_name: str, ext: str = "md", skip_prefix: str = None) -> tuple:
    """批量上传目录下所有指定扩展名的文件"""
    src = Path(source_dir)
    if not src.exists():
        print(f"  [WARN] Source directory not found: {source_dir}")
        return 0, 0

    files = sorted(src.rglob(f"*.{ext}"))
    success = 0
    failed = 0

    for f in files:
        if skip_prefix and f.name.startswith(skip_prefix):
            print(f"  [SKIP] {f.name}")
            continue
        if upload_file(str(f), kb_name):
            success += 1
        else:
            failed += 1
        time.sleep(SLEEP)

    return success, failed


def show_summary():
    """显示导入结果汇总"""
    print("\n" + "=" * 50)
    print("IMPORT SUMMARY")
    print("=" * 50)

    try:
        req = urllib.request.Request(f"{BASE_URL}/api/knowledge-bases")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())["data"]

        total_docs = 0
        total_chunks = 0
        for kb in data:
            docs = kb.get("document_count", 0)
            chunks = kb.get("chunk_count", 0)
            total_docs += docs
            total_chunks += chunks
            print(f"  {kb['name']}: {docs} docs, {chunks} chunks")

        print(f"\n  Total: {len(data)} KBs, {total_docs} docs, {total_chunks} chunks")
        print(f"  Dashboard: http://localhost:5173")
    except Exception as e:
        print(f"  Failed to get summary: {e}")


def main():
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    print("=" * 50)
    print("  RAGent Knowledge Base Importer")
    print("=" * 50)

    total_files = 0
    total_failures = 0

    for kb_def in KNOWLEDGE_BASES:
        print(f"\n{'─' * 50}")
        print(f"  Processing: {kb_def['name']}")
        print(f"{'─' * 50}")

        if create_kb(kb_def["name"], kb_def["description"]):
            ok, fail = batch_upload(
                kb_def["source_dir"],
                kb_def["name"],
                ext=kb_def.get("ext", "md"),
                skip_prefix=kb_def.get("skip_prefix"),
            )
            total_files += ok
            total_failures += fail

    print(f"\n{'=' * 50}")
    if total_failures == 0:
        print(f"  All done! {total_files} files imported successfully.")
    else:
        print(f"  Done: {total_files} OK, {total_failures} FAILED")
    print(f"{'=' * 50}")

    show_summary()


if __name__ == "__main__":
    main()
