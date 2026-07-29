# RAG-Agent

**RAG 知识库智能问答系统** —— 企业级 RAG 对话链路的端到端实现。

前后端分离架构：`backend/`（FastAPI 异步服务）+ `frontend/`（React + Vite 交互界面）。

---

## 目录

- [核心特性](#核心特性)
- [RAG 管线总览](#rag-管线总览)
- [技术栈](#技术栈)
- [快速开始](#快速开始)
- [API 端点](#api-端点)
- [项目结构](#项目结构)

---

## 核心特性

- **端到端 RAG Pipeline**：从文档摄取 → 分块 → 嵌入 → 检索 → 融合 → 重排序 → 生成的全链路实现
- **多策略分块**：Semantic-Recursive 语义递归分块（默认）、Block-Aware 智能分块、Fixed-Size 固定大小分块、Structure-Aware 结构感知分块
- **混合检索**：Milvus Lite 内嵌向量数据库，一次 hybrid_search 同时执行稠密向量检索 + BM25 全文检索 + RRF 融合
- **HyDE 假设文档嵌入**：LLM 生成假设性回答文档，用其 embedding 替代短查询检索，缩小语义鸿沟
- **Section 关联检索**：按章节 ID 自动扩展同 section 全部 chunk，确保 LLM 看到完整上下文
- **查询改写**：LLM 驱动的查询改写与多子问题拆分 + 子问题多路检索，提升召回精度
- **意图路由**：基于嵌入相似度的知识库路由，自动将问题分发到最相关的知识库
- **Cross-Encoder 重排序**：BGE-Reranker-v2-m3 精排候选结果，sigmoid 归一化
- **流式对话**：基于 SSE 的流式响应，支持思考过程展示与来源引用
- **对话记忆**：LlamaIndex ChatSummaryMemoryBuffer 管理 + LLM 自动摘要压缩
- **链路追踪**：完整 RAG 链路追踪（Trace），记录每个阶段的耗时与状态
- **本地模型**：BGE-M3 嵌入模型 + BGE-Reranker-v2-m3 重排序模型，全部本地运行
- **结构化输出**：Prompt 模板采用 Jinja2 渲染
- **存储层**：Milvus Lite（向量 + 全文索引）+ SQLite（元数据）

---

## RAG 管线总览

```
用户输入
    │
    ▼
┌──────────────────────────────────────────────┐
│  1. 查询改写 (QueryRewriteService)            │
│     • LLM 改写：消解指代、去除口语杂质        │
│     • 拆分子问题：复杂问题分解为多个子问题     │
│     • few-shot 示例驱动（论文/FAQ/通用）      │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  2. HyDE 假设文档嵌入                        │
│     • LLM 生成假设性回答文档（含方法关键词）  │
│     • 对假设文档做 embedding                 │
│     • 替代原始 query 做检索（缩小语义鸿沟）   │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  3. 意图路由 (IntentRouter)                   │
│     • 嵌入相似度匹配 → 路由到最相关的知识库   │
│     • 支持多知识库的自动分发                  │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  4. 混合检索 (Milvus hybrid_search)           │
│     ┌─────────────────┐  ┌───────────────┐    │
│     │ 稠密向量 ANN     │  │ BM25 全文检索  │    │
│     │ BGE-M3 → Milvus  │  │ FULLTEXT 索引  │    │
│     │ embedding 字段   │  │ content 字段   │    │
│     └────────┬────────┘  └───────┬───────┘    │
│              └──────┬───────────┘             │
│                     ▼                         │
│     • RRF 融合 (RRFRanker, k=60)              │
│     • Section 扩展 (按 section_id 拉取同章节)  │
│     • Cross-Encoder 重排序 (BGE-Reranker)     │
│     • 多路检索（主问题 + 各子问题分别检索）   │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  5. 上下文构建 + Prompt 组装                  │
│     • 加载对话历史（ChatSummaryMemoryBuffer）  │
│     • Jinja2 模板渲染系统/用户 Prompt         │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  6. 流式生成 (StreamChatPipeline)             │
│     • DeepSeek API / OpenAI 兼容接口          │
│     • SSE 流式输出（Token-by-token）          │
│     • 思考过程推送 + 来源引用推送             │
└──────────────────────────────────────────────┘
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
| 向量数据库 | Milvus Lite（内嵌） | 零依赖内嵌向量数据库，支持标量过滤 + BM25 全文索引 |
| 检索融合 | Milvus RRFRanker（内置） | 多通道结果的无缝聚合 |
| 分块策略 | Semantic-Recursive / Block-Aware / Fixed-Size / Structure-Aware | 语义递归分块为默认策略 |
| 文档解析 | 自研 5 层回退 Parser（pdfplumber→pdfminer→pypdf→LlamaIndex→PaddleOCR） | 支持中文 PDF 等复杂格式 |
| 元数据存储 | SQLite | 结构化存储，支持事务与外键 |
| 对话存储 | JSON 文件 | 每会话独立文件，轻量持久化 |
| Prompt 模板 | Jinja2 | 模板化的 Prompt 渲染引擎 |
| 链路追踪 | 自研 Trace 模块 | 全管线阶段耗时与状态记录 |

---

## 快速开始

### 1. 环境要求

- Python ≥ 3.10（推荐 3.12）
- Node.js ≥ 18
- 8GB+ RAM（本地模型推理）

### 2. 安装后端依赖

```bash
cd backend
pip install -r requirements.txt
pip install milvus-lite       # Milvus 内嵌引擎
```

### 3. 下载本地模型文件

系统需要 BGE-M3 嵌入模型和 BGE-Reranker-v2-m3 重排序模型，放置在 `backend/model/` 目录下：

```bash
cd backend/model
# BGE-M3: https://huggingface.co/BAAI/bge-m3
# BGE-Reranker: https://huggingface.co/BAAI/bge-reranker-v2-m3
```

### 4. 配置

```bash
cp config.example.yaml config.yaml
```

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

### 5. 启动后端

```bash
cd backend
python -m app.main
```

服务默认运行在 `http://localhost:8000`。

### 6. 启动前端

```bash
cd frontend
npm install
npm run dev
```

前端运行在 `http://localhost:5173`，已配置代理自动转发 API 请求到后端。

---

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/chat` | POST | SSE 流式对话 |
| `/api/knowledge-bases` | GET / POST | 知识库列表 / 创建 |
| `/api/knowledge-bases/{name}` | PUT / DELETE | 更新 / 删除知识库 |
| `/api/knowledge-bases/{name}/chunks` | GET | 分块列表（分页） |
| `/api/knowledge-bases/{name}/chunks/{id}/toggle` | PUT | 启用/禁用分块 |
| `/api/ingestion/upload` | POST | 上传文档并摄取 |
| `/api/ingestion/doc/{doc_id}/content` | GET | 文件内容预览 |
| `/api/ingestion/doc` | DELETE | 删除文档 |
| `/api/conversations` | GET / POST | 对话列表 / 创建 |
| `/api/conversations/{id}` | GET / PUT / DELETE | 对话详情 / 重命名 / 删除 |
| `/api/conversations/{id}/messages` | GET | 消息历史 |
| `/api/traces` | GET | Trace 列表 |
| `/api/traces/{trace_id}` | GET | Trace 详情（瀑布图） |
| `/health` | GET | 健康检查 |

---

## 项目结构

```
rag-agent/
├── backend/                        # 后端（FastAPI）
│   ├── app/
│   │   ├── main.py                 # 应用入口 + 依赖注入
│   │   ├── config.py               # 配置加载（Pydantic + YAML）
│   │   ├── api/                    # API 路由层
│   │   │   ├── chat.py             # SSE 流式对话
│   │   │   ├── knowledge.py        # 知识库 CRUD
│   │   │   ├── ingestion.py        # 文档上传摄取
│   │   │   ├── conversations.py    # 对话管理
│   │   │   └── trace.py            # 链路追踪
│   │   ├── core/                   # 核心业务逻辑
│   │   │   ├── pipeline.py         # RAG 管线编排（StreamChatPipeline）
│   │   │   ├── llm.py              # DeepSeek API 客户端
│   │   │   ├── embedding.py        # BGE-M3 嵌入服务
│   │   │   ├── rewrite.py          # 查询改写 + HyDE 假设文档生成
│   │   │   ├── intent.py           # 意图路由
│   │   │   ├── memory.py           # 对话记忆
│   │   │   ├── prompt.py           # Jinja2 Prompt 模板
│   │   │   ├── vector_store.py     # Milvus Lite 向量存储
│   │   │   ├── metadata.py         # SQLite 元数据存储
│   │   │   ├── trace.py            # 链路追踪
│   │   │   ├── db_migration.py     # 数据迁移（ChromaDB→Milvus）
│   │   │   ├── chunking/           # 分块策略
│   │   │   │   ├── base.py                     # 策略接口与工厂
│   │   │   │   ├── semantic_recursive.py       # 语义递归分块（默认）
│   │   │   │   ├── sentence_window.py          # 句子窗口分块
│   │   │   │   ├── block_aware.py              # Block-Aware 智能分块
│   │   │   │   ├── fixed_size.py               # 固定大小分块
│   │   │   │   ├── structure_aware.py          # 结构感知分块
│   │   │   │   └── service.py                  # 分块调度服务
│   │   │   └── retrieval/          # 检索
│   │   │       ├── engine.py       # 检索引擎（含 Section 扩展）
│   │   │       └── rerank.py       # Cross-Encoder 重排序
│   │   ├── ingestion/              # 文档摄取
│   │   │   ├── pipeline.py         # 摄取管线
│   │   │   ├── loader.py           # 文件加载
│   │   │   └── parsers.py          # 5 层回退 PDF 解析器
│   │   └── models/                 # 数据模型
│   │       ├── schemas.py          # Pydantic API 模型
│   │       └── chunk.py            # 分块领域模型
│   ├── templates/                  # Jinja2 Prompt 模板
│   ├── storage/                    # 运行时数据（gitignored）
│   │   ├── milvus/                 # Milvus Lite 持久化
│   │   ├── metadata/               # SQLite 元数据
│   │   ├── conversations/          # 对话记录 JSON
│   │   ├── traces/                 # 链路追踪
│   │   └── uploads/                # 上传文件
│   ├── model/                      # 本地模型（gitignored）
│   ├── config.example.yaml         # 配置示例
│   ├── requirements.txt            # Python 依赖
│   └── tests/                      # 测试
├── frontend/                       # 前端（React + Vite + Tailwind）
│   ├── src/
│   │   ├── api/                    # API 调用
│   │   ├── components/             # UI 组件
│   │   ├── context/                # 全局状态
│   │   └── pages/                  # 页面（前台 + 后台管理）
│   └── package.json
└── README.md
```
