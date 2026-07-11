#!/bin/bash
# RAGent 知识库批量导入脚本 (Windows 兼容版)
# 使用: cd data && bash import.sh

BASE_URL="http://localhost:8000"
SLEEP_BETWEEN=0.5

# ==================== 工具函数 ====================
create_kb() {
  local name="$1"
  local desc="$2"
  echo "[KB] 创建知识库: ${name}"
  # Windows bash 不支持中文 JSON，用 python 生成
  python -c "
import json, urllib.request
data = json.dumps({'name': '${name}', 'description': '${desc}'}).encode('utf-8')
req = urllib.request.Request('${BASE_URL}/api/knowledge-bases', data=data, headers={'Content-Type': 'application/json'}, method='POST')
resp = urllib.request.urlopen(req)
print(json.loads(resp.read())['data']['name'])
"
}

upload_file() {
  local file="$1"
  local kb="$2"
  local fname=$(basename "$file")
  echo "  [UPLOAD] ${fname} -> ${kb}"
  # 用 python 处理 multipart upload 避免 curl 编码问题
  python -c "
import sys, json, os, mimetypes
from urllib.request import Request, urlopen
from urllib.parse import quote
import io

boundary = '----RAGENTBOUNDARY'
filepath = '${file}'.replace('\\\\', '/')
kb_name = '${kb}'

with open(filepath, 'rb') as f:
    file_data = f.read()

fname = os.path.basename(filepath)
body = b''
body += b'--' + boundary.encode() + b'\r\n'
body += f'Content-Disposition: form-data; name=\"file\"; filename=\"{fname}\"\r\n'.encode()
body += b'Content-Type: application/octet-stream\r\n\r\n'
body += file_data + b'\r\n'
body += b'--' + boundary.encode() + b'\r\n'
body += b'Content-Disposition: form-data; name=\"kb_name\"\r\n\r\n'
body += kb_name.encode() + b'\r\n'
body += b'--' + boundary.encode() + b'--\r\n'

req = Request('${BASE_URL}/api/ingestion/upload', data=body)
req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
resp = urlopen(req)
result = json.loads(resp.read())
if result.get('success'):
    print(f'    -> OK: {result.get(\"message\", \"\")}')
else:
    print(f'    -> FAIL: {result.get(\"message\", \"\")}')
" 2>&1 | tail -1
  sleep ${SLEEP_BETWEEN}
}

batch_upload() {
  local dir="$1"
  local kb="$2"
  local ext="${3:-md}"
  local count=0
  for f in $(find "$dir" -name "*.${ext}" -type f | sort); do
    upload_file "$f" "$kb"
    count=$((count + 1))
  done
  echo "  [DONE] ${kb}: ${count} files"
}

echo "========================================"
echo "  RAGent Knowledge Base Import"
echo "========================================"
echo ""

# ==================== 1. 企业制度 ====================
echo "--- 1/3 Enterprise Samples ---"
create_kb "hr-policies" "企业人力资源与 IT 支持制度文档"
batch_upload "sources/java-samples/group" "hr-policies" "md"

create_kb "tech-standards" "技术安全规范文档"
for f in $(find "sources/java-samples/biz" -name "*.md" -type f | sort); do
  upload_file "$f" "tech-standards"
done
echo ""

# ==================== 2. FastAPI 文档 ====================
echo "--- 2/3 FastAPI Chinese Docs ---"
create_kb "fastapi-docs" "FastAPI 官方中文文档"

# 排除 _llm-test.md 这样的非文档文件
for f in $(find "sources/fastapi/docs/zh/docs" -name "*.md" -type f | sort); do
  fname=$(basename "$f")
  # 跳过非文档文件
  if [[ "$fname" == _* ]]; then
    echo "  [SKIP] ${fname}"
    continue
  fi
  upload_file "$f" "fastapi-docs"
done
echo ""

# ==================== 3. 汇总 ====================
echo "--- Summary ---"
python -c "
import json, urllib.request
resp = urllib.request.urlopen('${BASE_URL}/api/knowledge-bases')
data = json.loads(resp.read())['data']
for kb in data:
    print(f'  {kb[\"name\"]}: {kb.get(\"document_count\",0)} docs, {kb.get(\"chunk_count\",0)} chunks')
print(f'  Total: {len(data)} knowledge bases')
"

echo ""
echo "========================================"
echo "  Import complete! Open http://localhost:5173"
echo "========================================"
