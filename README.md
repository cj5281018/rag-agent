# RAG-Agent

**RAG 知识库智能问答系统** —— 专注企业级 RAG 对话链路的端到端实现。

前后端分离架构：`backend/`（FastAPI 异步服务）+ `frontend/`（React + Vite 交互界面）。

---

## 目录

- [核心特性](#核心特性)
- [RAG 管线总览](#rag-管线总览)
- [技术栈](#技术栈)
- [快速开始](#快速开始)
- [API 端点](#api-端点)
- [项目结构](#项目结构)
- [运行测试](#运行测试)

---

## 核心特性

- **端到端 RAG Pipeline**：从文档摄取 → 分块 → 嵌入 → 检索 → 融合 → 重排序 → 生成的全链路实现
- **多策略分块**：Block-Aware 智能分块（按段落/表格/代码/列表逐类型处理）、Fixed-Size 固定大小分块、Structure-Aware 结构感知分块
- **混合检索**：向量检索（ChromaDB）+ 关键词检索（BM25）双通道并行，互补召回
- **查询改写**：LLM 驱动的查询改写与多子问题拆分，提升复杂问题的召回精度
- **意图路由**：基于嵌入相似度的知识库路由，自动将问题分发到最相关的知识库
- **多通道融合**：RRF（倒数排名融合）算法聚合多通道结果，最终由 Cross-Encoder 重排序精排
- **流式对话**：基于 SSE（Server-Sent Events）的流式响应，支持思考过程展示与来源引用
- **对话记忆**：对话历史管理 + LLM 自动摘要压缩，支持长对话
- **链路追踪**：完整 RAG 链路追踪（Trace），记录每个阶段的耗时与状态，便于诊断优化
- **本地模型**：BGE-M3 嵌入模型 + BGE-Reranker-v2-m3 重排序模型，全部本地运行，无需外部 API
- **结构化输出**：Prompt 模板采用 Jinja2 渲染，支持格式化生成

---

## RAG 管线总览

```
用户输入
    │
    ▼
┌──────────────────────────────────────────────────┐
│  1. 查询改写 (QueryRewriteService)               │
│     • LLM 改写：消除歧义、补全上下文              │
│     • 子问题拆分：分解复杂问题为多个子问题         │
└──────────────────┬───────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────┐
│  2. 意图路由 (IntentRouter)                      │
│     • 嵌入相似度匹配 → 路由到最相关的知识库       │
│     • 支持多知识库的自动分发                      │
└──────────────────┬───────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────┐
│  3. 混合检索 (RetrievalEngine)                   │
│     ┌────────────────┐  ┌────────────────┐       │
│     │ 向量检索通道    │  │ 关键词检索通道  │      │
│     │ ChromaDB       │  │ BM25           │      │
│     │ 语义相似度搜索  │  │ 词频精确匹配    │      │
│     └────────┬───────┘  └───────┬────────┘      │
│              └────────┬────────┘                │
│                       ▼                         │
│     • 去重 (Deduplication)                      │
│     • RRF 融合 (Reciprocal Rank Fusion)          │
│     • Cross-Encoder 重排序 (BGE-Reranker)       │
└──────────────────┬───────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────┐
│  4. 上下文构建 + Prompt 组装                     │
│     • 加载对话历史（含摘要压缩）                  │
│     • Jinja2 模板渲染系统/用户 Prompt            │
└──────────────────┬───────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────┐
│  5. 流式生成 (StreamChatPipeline)                │
│     • DeepSeek API / OpenAI 兼容接口             │
│     • SSE 流式输出（Token-by-token）             │
│     • 思考过程推送 + 来源引用推送                │
└──────────────────────────────────────────────────┘
```

---

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| Web 框架 | FastAPI | 异步高性能 Python Web 框架 |
| 前端 | React 18 + TypeScript + Vite + Tailwind CSS | 现代化前端技术栈 |
| Chat LLM | DeepSeek API（OpenAI 兼容） | 支持流式输出的高性能对话模型 |
| 嵌入模型 | BGE-M3（sentence-transformers） | 本地运行，1024 维，支持多语言 |
| 重排序模型 | BGE-Reranker-v2-m3（Cross-Encoder） | 本地交叉编码器，精排候选片段 |
| 向量数据库 | ChromaDB | 轻量级持久化向量数据库 |
| 关键词检索 | rank_bm25 | OKapi BM25 算法，按知识库独立索引 |
| 检索融合 | RRF（Reciprocal Rank Fusion） | 多通道结果的无缝聚合 |
| 分块策略 | Block-Aware / Fixed-Size / Structure-Aware | 灵活适配不同文档类型 |
| 文档解析 | LlamaIndex + 自研 Parser | 支持多格式文档解析 |
| 元数据存储 | JSON 文件 | 知识库与对话记录的持久化 |
| Prompt 模板 | Jinja2 | 模板化的 Prompt 渲染引擎 |
| 链路追踪 | 自研 Trace 模块 | 全管线阶段耗时与状态记录 |

---

## 快速开始

### 1. 安装后端依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 下载本地模型文件

系统需要 BGE-M3 嵌入模型和 BGE-Reranker-v2-m3 重排序模型，放置在 `backend/model/` 目录下：

```bash
cd backend/model
# BGE-M3: https://huggingface.co/BAAI/bge-m3
# BGE-Reranker: https://huggingface.co/BAAI/bge-reranker-v2-m3
```

### 3. 配置

编辑 `backend/config.yaml`，设置 DeepSeek API Key：

```yaml
deepseek:
  api_key: "your-deepseek-api-key"
  base_url: "https://api.deepseek.com"
  chat_model: "deepseek-chat"
```

或设置环境变量：

```bash
export DEEPSEEK_API_KEY="your-deepseek-api-key"
```

配置文件涵盖：服务器参数、LLM 参数、嵌入与重排序模型路径、向量数据库持久化目录、分块参数（三种策略各自独立配置）、检索参数（top_k、RRF 常数、候选集大小）、记忆管理参数、文件上传限制等。

### 4. 启动后端

```bash
cd backend
python -m app.main
```

服务默认运行在 `http://localhost:8000`。

### 5. 启动前端（可选）

```bash
cd frontend
npm install   # 首次运行需要
npm run dev
```

前端运行在 `http://localhost:5173`，已配置代理自动转发 API 请求到后端。

---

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

### 检索评估（查看检索中间结果）
```bash
curl "http://localhost:8000/api/eval?question=测试&kb_names=my-kb"
```

### 查看链路追踪
```bash
curl "http://localhost:8000/api/traces?page=1&size=10"
```

---

## 项目结构

```
rag-agent/
├── backend/                   # 后端（FastAPI）
│   ├── app/                   # 应用代码
│   │   ├── main.py            # 应用入口 + 依赖注入组件装配
│   │   ├── config.py          # 配置加载与解析
│   │   ├── api/               # API 端点
│   │   │   ├── chat.py        # SSE 流式对话
│   │   │   ├── knowledge.py   # 知识库 CRUD
│   │   │   ├── ingestion.py   # 文档上传摄取
│   │   │   ├── conversations.py # 对话管理
│   │   │   ├── traces.py      # 链路追踪查询
│   │   │   └── eval.py        # 检索评估
│   │   ├── core/              # 核心业务逻辑
│   │   │   ├── pipeline.py    # RAG 对话管线编排（StreamChatPipeline）
│   │   │   ├── llm.py         # DeepSeek API / OpenAI 兼容客户端
│   │   │   ├── embedding.py   # BGE-M3 嵌入服务
│   │   │   ├── rewrite.py     # 查询改写 + 子问题拆分
│   │   │   ├── intent.py      # 基于嵌入相似度的意图路由
│   │   │   ├── memory.py      # 对话记忆 + 摘要压缩
│   │   │   ├── prompt.py      # Jinja2 Prompt 模板构建
│   │   │   ├── vector_store.py # ChromaDB 向量存储封装
│   │   │   ├── tracer.py      # RAG 链路追踪
│   │   │   ├── chunking/      # 分块策略
│   │   │   │   ├── base.py    # 策略接口与工厂
│   │   │   │   ├── block_aware.py   # Block-Aware 智能分块
│   │   │   │   ├── fixed_size.py    # 固定大小分块
│   │   │   │   ├── structure_aware.py # 结构感知分块
│   │   │   │   └── service.py # 分块调度服务
│   │   │   └── retrieval/     # 检索
│   │   │       ├── engine.py  # 检索引擎（多通道 + 后处理管线）
│   │   │       ├── channels.py # 搜索通道（向量/关键词）
│   │   │       ├── fusion.py  # RRF 融合
│   │   │       └── rerank.py  # Cross-Encoder 重排序
│   │   ├── ingestion/         # 文档摄取
│   │   │   ├── pipeline.py    # 摄取管线（解析→分块→嵌入→索引）
│   │   │   ├── loader.py      # 文件加载
│   │   │   └── parsers.py     # 文档解析器
│   │   └── models/            # 数据模型
│   │       ├── schemas.py     # Pydantic API 模型
│   │       └── chunk.py       # 分块领域模型
│   ├── templates/             # Prompt 模板（Jinja2）
│   ├── storage/               # 运行时数据
│   │   ├── chroma/            # ChromaDB 持久化
│   │   ├── bm25/              # BM25 索引（pickle）
│   │   ├── conversations/     # 对话记录
│   │   ├── traces/            # 链路追踪记录
│   │   └── uploads/           # 上传文件
│   ├── model/                 # 本地模型文件
│   │   ├── bge-m3/            # BGE-M3 嵌入模型
│   │   └── bge-reranker-v2-m3/ # BGE-Reranker 重排序模型
│   ├── config.yaml            # 主配置文件
│   ├── config.example.yaml    # 配置示例
│   ├── requirements.txt       # Python 依赖
│   └── tests/                 # 测试目录
├── frontend/                  # 前端（React + Vite）
│   ├── src/
│   │   ├── api/               # API 调用封装
│   │   ├── components/        # UI 组件
│   │   ├── context/           # 状态管理
│   │   └── pages/             # 页面
│   └── package.json
└── README.md
```

---

## 运行测试

```bash
cd backend
pytest tests/ -v
```

---

## 链路追踪

系统内置完整的 RAG 链路追踪模块，自动记录每次对话的每个阶段耗时和状态：

```json
{
  "traceId": "uuid",
  "traceName": "rag-stream-chat",
  "status": "success",
  "durationMs": 3245.67,
  "nodes": [
    {"nodeName": "查询改写", "nodeType": "rewrite", "durationMs": 523.1, "status": "success"},
    {"nodeName": "意图路由", "nodeType": "intent", "durationMs": 45.2, "status": "success"},
    {"nodeName": "向量检索", "nodeType": "retrieve", "durationMs": 156.3, "status": "success"},
    {"nodeName": "关键词检索", "nodeType": "retrieve", "durationMs": 12.8, "status": "success"},
    {"nodeName": "重排序", "nodeType": "rerank", "durationMs": 89.5, "status": "success"},
    {"nodeName": "LLM 生成", "nodeType": "llm", "durationMs": 2418.7, "status": "success"}
  ]
}
```

通过追踪数据可以精准定位 RAG 链路中的瓶颈环节，为系统优化提供数据支撑。
