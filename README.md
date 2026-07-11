# RAGent-Python

Python 简化版 RAG 智能体——从 Java 版 [ragent](https://github.com/nageoffer/ragent) 重构而来，专注 RAG + 对话核心链路。

前后端分离架构：`backend/`（FastAPI）+ `frontend/`（React + Vite）。

## 技术栈

| 组件 | 选型 |
|------|------|
| Web 框架 | FastAPI |
| 前端 | React 18 + TypeScript + Vite + Tailwind CSS |
| Chat LLM | DeepSeek API (OpenAI 兼容) |
| Embedding | BGE-M3 (sentence-transformers, 本地) |
| Reranker | BGE-Reranker-v2-m3 (Cross-Encoder, 本地) |
| 向量数据库 | ChromaDB |
| 关键词检索 | rank_bm25 |
| RAG 框架 | LlamaIndex (仅文档解析) |
| 元数据存储 | JSON 文件 |
| Prompt 模板 | Jinja2 |
| 分块策略 | Block-Aware / Fixed-Size / Structure-Aware |

## 快速开始

### 1. 安装后端依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 配置

编辑 `backend/config.yaml`，设置 DeepSeek API Key：

```yaml
deepseek:
  api_key: "your-deepseek-api-key"
```

或设置环境变量：

```bash
export DEEPSEEK_API_KEY="your-deepseek-api-key"
```

### 3. 启动后端

```bash
cd backend
python -m app.main
```

服务默认运行在 `http://localhost:8000`。

### 4. 启动前端（可选）

```bash
cd frontend
npm install   # 首次运行需要
npm run dev
```

前端运行在 `http://localhost:5173`，已配置代理自动转发 API 请求到后端。

## 项目结构

```
ragent-python/
├── backend/                # 后端（FastAPI）
│   ├── app/                # 应用代码
│   │   ├── main.py         # 应用入口 + 组件装配
│   │   ├── config.py       # 配置加载
│   │   ├── api/            # API 端点
│   │   │   ├── chat.py     # SSE 流式对话
│   │   │   ├── knowledge.py # 知识库 CRUD
│   │   │   ├── ingestion.py # 文档上传摄取
│   │   │   └── eval.py     # 检索评估
│   │   ├── core/           # 核心逻辑
│   │   │   ├── pipeline.py # RAG 对话管线编排
│   │   │   ├── llm.py      # DeepSeek API 客户端
│   │   │   ├── embedding.py # BGE-M3 嵌入服务
│   │   │   ├── rewrite.py  # 查询改写 + 子问题拆分
│   │   │   ├── intent.py   # 意图路由
│   │   │   ├── memory.py   # 对话记忆 + 摘要压缩
│   │   │   ├── prompt.py   # Prompt 模板构建
│   │   │   ├── vector_store.py # ChromaDB 向量存储
│   │   │   ├── chunking/   # 分块策略
│   │   │   └── retrieval/  # 检索
│   │   ├── ingestion/      # 文档摄取
│   │   └── models/         # 数据模型
│   ├── templates/          # Prompt 模板 (Jinja2)
│   ├── storage/            # 运行时数据
│   ├── model/              # 本地模型文件
│   ├── config.yaml         # 主配置文件
│   ├── requirements.txt
│   └── tests/
├── frontend/               # 前端（React + Vite）
│   ├── src/
│   │   ├── api/            # API 调用封装
│   │   ├── components/     # UI 组件
│   │   ├── context/        # 状态管理
│   │   └── pages/          # 页面
│   ├── package.json
│   └── vite.config.ts
└── README.md
```

## API 端点

### 健康检查
```bash
curl http://localhost:8000/health
```

### 创建知识库
```bash
curl -X POST http://localhost:8000/api/knowledge-bases \
  -H "Content-Type: application/json" \
  -d '{"name": "my-kb", "description": "My knowledge base"}'
```

### 上传文档
```bash
curl -X POST http://localhost:8000/api/ingestion/upload \
  -F "file=@/path/to/document.pdf" \
  -F "kb_name=my-kb"
```

### 对话（SSE 流式）
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "文档讲了什么？", "conversation_id": ""}'
```

### 评估（检索质量）
```bash
curl "http://localhost:8000/api/eval?question=测试&kb_names=my-kb"
```

## 运行测试

```bash
cd backend
pytest tests/ -v
```

## 与 Java 版的差异

| 特性 | Java 版 | Python 版 |
|------|---------|-----------|
| Web 框架 | Spring Boot | FastAPI |
| Chat LLM | 多 provider 路由 | DeepSeek API |
| 向量库 | Milvus / PGVector | ChromaDB |
| 关键词 | Elasticsearch | rank_bm25 |
| 分块策略 | Block-Aware + 文本 | ✅ 相同 |
| 意图路由 | LLM 树形分类 | embedding 相似度 |
| MCP 工具 | ✅ 支持 | ❌ 省略 |
| DAG 引擎 | 动态 DAG | 线性管线 |
| 消息队列 | RocketMQ | ❌ 同步处理 |
| 分布式锁 | Redisson | ❌ 单实例 |
| RAG 评估 | ✅ | ✅ 简化版 |
| 对话记忆 | JDBC 存储 | JSON 文件 |
