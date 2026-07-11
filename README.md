# RAG-Agent

**RAG 知识库智能问答系统** —— 专注企业级 RAG 对话链路的端到端实现。

前后端分离架构：`backend/`（FastAPI 异步服务）+ `frontend/`（React + Vite 交互界面）。

---

## 目录

- [核心特性](#核心特性)
- [RAG 管线总览](#rag-管线总览)
- [技术栈](#技术栈)
- [RAG 链路深度解析](#rag-链路深度解析)
  - [1. 数据摄取](#1-数据摄取)
  - [2. 分块策略](#2-分块策略)
  - [3. 向量嵌入](#3-向量嵌入)
  - [4. 索引构建](#4-索引构建)
  - [5. 查询改写](#5-查询改写)
  - [6. 意图路由](#6-意图路由)
  - [7. 混合检索](#7-混合检索)
  - [8. 结果融合与重排序](#8-结果融合与重排序)
  - [9. 记忆管理](#9-记忆管理)
  - [10. Prompt 构建](#10-prompt-构建)
  - [11. 流式生成](#11-流式生成)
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

## RAG 链路深度解析

### 1. 数据摄取

支持上传多种格式文档，自动解析并进入 RAG 链路：

| 格式 | 类型 | 解析方式 |
|------|------|----------|
| `.pdf` | PDF 文档 | LlamaIndex + 自研 OCR（PaddleOCR 可选） |
| `.docx` | Word 文档 | LlamaIndex 解析 |
| `.md` | Markdown | 直接文本解析 |
| `.txt` | 纯文本 | 直接文本解析 |
| `.csv` | 表格数据 | CSV 解析 |
| `.xlsx` | Excel 表格 | XLSX 解析 |

文件上传后按知识库分组存储，路径结构为 `{upload_dir}/{kb_name}/{uuid}_{filename}`。

### 2. 分块策略

系统提供三种分块策略，可通过配置动态切换：

| 策略 | 适用场景 | 工作机制 |
|------|----------|----------|
| **Block-Aware** | 结构化文档（含标题/表格/代码/列表） | 识别文档块类型（段落、表格、代码块、列表、标题），按类型分别处理后将相邻小块贪婪打包，最大程度保留文档结构语义 |
| **Structure-Aware** | 半结构化文本（含章节的自然文本） | 基于段落边界和标题层级感知文档结构，在保持语义完整性的前提下进行分块 |
| **Fixed-Size** | 任意纯文本 | 按固定 token 数切分，支持 overlap 重叠窗口，保证覆盖连续性 |

Block-Aware 策略是系统默认配置，它模拟了人类阅读文档的方式——按段落、表格、列表等逻辑单元分块，而非机械地按字数截断。

### 3. 向量嵌入

- **模型**：BGE-M3（BAAI/bge-m3）
- **维度**：1024 维
- **运行方式**：本地推理（sentence-transformers），支持 CPU/GPU
- **特性**：Dense + Sparse 联合编码，多语言支持（中/英/多语）
- **嵌入时机**：文档摄取时批量嵌入（自动按 batch_size 分批）；查询时单条实时嵌入
- **归一化**：所有嵌入输出经过 L2 归一化，余弦相似度等价于内积

### 4. 索引构建

系统构建两类互补索引：

| 索引类型 | 技术 | 存储方式 | 检索方式 |
|----------|------|----------|----------|
| **向量索引** | ChromaDB | 持久化到磁盘（HNSW 近似最近邻） | 语义相似度搜索 |
| **关键词索引** | BM25（rank_bm25） | Pickle 文件按知识库持久化 | 词频-逆文档频率精确匹配 |

每个知识库独立维护自己的向量集合和 BM25 语料库，支持独立检索与更新。

### 5. 查询改写

基于 LLM 的查询改写服务（QueryRewriteService），负责两个任务：

1. **改写**：将用户问题改写得更清晰、更适合检索。例如对指代不明的代词根据对话历史进行消歧。
2. **子问题拆分**：如果用户问题包含多个独立的子问题，自动拆分为多个短问题。例如 _"什么是 RAG？它和传统搜索有什么区别？"_ → `["什么是RAG？", "RAG和传统搜索有什么区别？"]`

改写结果以结构化 JSON 输出，系统自动解析。若 LLM 不可用，回退到基于标点符号的规则拆分。

### 6. 意图路由

IntentRouter 基于嵌入相似度将问题路由到最相关的知识库：

1. 每个知识库注册时附带一段描述文本
2. 计算知识库描述的嵌入向量（预计算缓存）
3. 用户查询时实时计算查询嵌入与各知识库描述的余弦相似度
4. 路由到相似度高于阈值（默认 0.3）的知识库

对于拆分后的多子问题，每个子问题可独立路由到不同的知识库，最终检索结果取并集。

### 7. 混合检索

检索引擎（RetrievalEngine）通过 `asyncio.gather` 并行执行多个搜索通道：

| 通道 | 类型 | 检索对象 | 特点 |
|------|------|----------|------|
| **VectorSearchChannel** | 语义检索 | ChromaDB 向量索引 | 理解语义相关性，处理同义词与近义表达 |
| **KeywordSearchChannel** | 关键词检索 | BM25 倒排索引 | 精确词匹配，适合专有名词与代码片段 |

双通道并行，互为补充，有效避免单一检索方式的盲区。

### 8. 结果融合与重排序

检索结果经过三级后处理管线：

```
多通道检索结果
    │
    ▼
1. 去重 (DeduplicationPostProcessor)
   • 按 chunk ID 去重，冲突时保留最高分
    │
    ▼
2. RRF 融合 (RRFFusion)
   • 公式：score(c) = Σ(1 / (k + rank_in_channel))
   • 常数 k = 60，仅多通道时激活
   • 截断到 candidate_limit = 30 供下游精排
    │
    ▼
3. Cross-Encoder 重排序 (CrossEncoderReranker)
   • BGE-Reranker-v2-m3 本地模型
   • 对 (query, chunk_text) 逐对打分
   • Sigmoid 归一化到 0~1
   • 返回 top_n 最相关片段
```

这种 **"粗排 + 精排"** 的分级策略在保证检索质量的同时兼顾了性能——向量检索快速召回大量候选，Cross-Encoder 对少量候选进行精确排序。

### 9. 记忆管理

ConversationMemoryService 管理多轮对话历史：

- **存储**：每条对话独立 JSON 文件，按对话 ID 索引
- **加载**：自动前置摘要（如有），截取最近 max_turns 轮完整消息
- **自动摘要压缩**：当对话超过 summary_start_turns 轮时，异步触发 LLM 摘要，将早期消息压缩为一段摘要，保持上下文窗口大小可控
- **标题生成**：自动根据用户首条问题生成对话标题（LLM 驱动）
- **持久化**：实时持久化，支持宕机恢复

### 10. Prompt 构建

RAGPromptService 使用 Jinja2 模板引擎构建系统 Prompt 和用户 Prompt：

- 支持系统角色定义、知识库上下文注入、对话历史嵌入、引用格式控制
- 模板与代码分离，便于调试和迭代
- 支持格式化输出指令，引导 LLM 生成结构化响应

### 11. 流式生成

StreamChatPipeline 是 RAG 对话的中央编排器，完整阶段序列：

```
load_memory() → rewrite_query() → resolve_intent()
    → [短路检查：无检索需求则直接走 LLM]
    → retrieve() → stream_response()
```

对话响应通过 SSE（Server-Sent Events）实时推送，客户端按事件类型消费：

| 事件类型 | 用途 |
|----------|------|
| `text` | 生成内容片段 |
| `thinking` | 模型思考过程 |
| `sources` | 检索引用来源 |
| `done` | 响应结束 |
| `error` | 错误信息 |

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
