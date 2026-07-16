# RAGent 项目问题与解决方案全景

> 记录日期：2026-07-11  
> 项目：RAGent-Python（基于 FastAPI + ChromaDB + DeepSeek 的企业级 RAG 智能问答系统）

本文档记录项目从零搭建到企业级优化过程中遇到的所有关键问题、根因分析和解决方案，可用于面试讲述项目经历。

---

## 目录

1. [架构设计](#一架构设计决策)
2. [文档摄取](#二文档摄取层)
3. [检索与分块](#三检索与分块层)
4. [会话与持久化](#四会话与持久化层)
5. [前端与用户体验](#五前端与用户体验层)
6. [PDF 解析与 OCR](#六pdf-解析与-ocr)
7. [表尾字段检索优化](#七表尾字段检索优化已解决)

---

## 一、架构设计决策

### 1.1 前后端分离 + 后台管理

**背景**：项目初期所有页面（聊天、知识库、评估）混在一个侧边栏中，不符合企业级"前台面向用户、后台面向管理员"的使用场景。

**决策**：
- **前台** `/`：纯聊天页，侧边栏只有会话列表 + 底部"后台管理"入口
- **后台** `/admin/*`：独立的 AdminLayout + 侧边栏，包含知识库管理和链路追踪
- 与原项目的架构保持一致

**实施**：
- 前端目录重组为 `pages/front/` + `pages/admin/`
- 后台侧边栏独立于前台，有"回到前台"链接
- 路由变更：`/knowledge` → `/admin/knowledge`，`/eval` → 删除（改为自动追踪）

**涉及文件**：
- `frontend/src/pages/front/Layout.tsx` — 前台布局
- `frontend/src/pages/admin/AdminLayout.tsx` — 后台布局
- `frontend/src/App.tsx` — 路由分离

---

### 1.2 自动链路追踪 vs 手动评估

**背景**：原项目有 `/api/eval` 手动评估接口，但用户期望每次对话自动记录执行链路，后台可视化查看。

**决策**：删除手动评估 API，改为 Pipeline 自动埋点 → TraceManager → 后台瀑布图。

**管线每个阶段自动记录**：
```
加载记忆(1ms) → 查询改写(1094ms) → 意图路由(0ms) → 多通道检索(13.9s) → LLM生成(1.6s)
             总耗时: 16.6s
```

**实施**：
- `backend/app/core/tracer.py` — TraceManager（JSON 文件存储，限制 500 条）
- `backend/app/core/pipeline.py` — `_t()` / `_e()` 微埋点函数
- `backend/app/api/traces.py` — 分页列表 + 详情 API
- `frontend/src/pages/admin/TraceListPage.tsx` — 统计卡片 + 分页表格
- `frontend/src/pages/admin/TraceDetailPage.tsx` — 瀑布图 + 节点详情

---

## 二、文档摄取层

### 2.1 MD5 去重防止重复上传

**问题**：同一份文档被多次上传到同一知识库，产生重复分块，浪费存储空间且影响检索质量。

**解决**：上传时计算文件内容 MD5 → 写入 `metadata.json` 的 `content_hash` 字段 → 下次上传前先查 hash，命中则拦截。

```python
# backend/app/api/ingestion.py
content = await file.read()
content_hash = hashlib.md5(content).hexdigest()
existing = _pipeline.find_document_by_hash(kb_name, content_hash)
if existing:
    return ApiResponse(success=False, message="文档已存在（内容重复），跳过上传")
```

**拓展**：同时增加了文档删除 API（`DELETE /api/ingestion/doc`），删除时清除 ChromaDB 向量 + BM25 索引 + metadata 记录。

**涉及文件**：
- `backend/app/api/ingestion.py` — 上传去重 + 删除端点
- `backend/app/ingestion/pipeline.py` — `find_document_by_hash()` + `delete_document()`

---

### 2.2 ChromaDB 中文知识库名报错

**问题**：创建知识库"学习笔记"后上传文档报错 `NameError: Expected a name containing 3-512 characters from [a-zA-Z0-9._-]`。

**根因**：ChromaDB 集合名不允许中文，代码直接拼接 `kb_学习笔记` 作为集合名。

**解决**：在 `vector_store.py` 的 `_collection_name()` 中检测非 ASCII 字符 → 自动用 MD5 hash 生成兼容集合名，同时将真实 `kb_name` 存入集合 metadata 保证检索不受影响。

```python
# backend/app/core/vector_store.py
safe = re.sub(r'[^a-zA-Z0-9._-]', '_', kb_name)
if safe != kb_name:
    short_hash = hashlib.md5(kb_name.encode()).hexdigest()[:12]
    return f"{prefix}kb_{short_hash}"
return f"{prefix}{safe}"
```

---

## 三、检索与分块层

### 3.1 重排序分数超过 100%

**问题**：前端来源面板的置信度显示为 120%、350% 等。

**根因**：`rerank.py` 直接把 `CrossEncoder.predict()` 返回的原始 logits 赋值给 `chunk.score`。CrossEncoder 的 logits 是未归一化的实数（可为负或 > 1），而前端用 `score * 100` 显示百分比。

**解决**：后端正则化 logits → sigmoid 函数 `1/(1+e^(-x))` 归一化到 0~1，前端加 `Math.min` 兜底截断。

```python
# backend/app/core/retrieval/rerank.py
s = float(score)
chunk.score = 1.0 / (1.0 + math.exp(-s))  # sigmoid → 0~1
```

---

### 3.2 知识库选择器失效

**问题**：前端选择特定知识库后，回答仍然来自全部知识库。

**根因**：`pipeline.py` 的意图路由（`_stage_intent`）使用 embedding 相似度自动匹配知识库，完全忽略了用户通过 `kb_names` 参数指定的知识库。

**解决**：在 `StreamChatContext` 增加 `kb_names` 字段，`_stage_intent` 中判断：如果用户指定了知识库，直接使用，跳过自动意图路由。

```python
# backend/app/core/pipeline.py
async def _stage_intent(self, ctx):
    if ctx.kb_names:           # 用户已指定 → 直接使用
        ctx.target_kbs = ctx.kb_names
        return
    ctx.target_kbs = self._intent_router.get_all_target_kbs(ctx.rewrite_result)
```

---

### 3.3 OCR 识别成功但表尾字段检索不到

详见 [第七章](#七表尾字段检索优化已解决)。（已修复）

---

## 四、会话与持久化层

### 4.1 LLM 自动生成会话标题

**问题**：所有新会话统一显示"新会话 1"，用户无法区分。

**解决**：参照原项目会话标题生成逻辑，在 SSE 流式回答完成后用 LLM 根据用户第一句话生成标题。

**流程**：
```
用户发送"年假有几天？" → SSE 流式回答 → LLM 生成标题"节假日天数规定"
→ SSE title 事件 → 前端自动更新侧边栏
```

**数据结构增强**：`conversations.json` 增加 `title`、`created_at`、`updated_at`、`message_count` 字段。

**涉及文件**：
- `backend/app/core/memory.py` — `generate_title()` + `list_conversations()` + `rename_conversation()`
- `backend/app/api/chat.py` — 流式完成后发送 title 事件
- `backend/app/api/conversations.py` — 会话 CRUD API
- `frontend/src/context/chat.tsx` — 解析 title 事件并更新 store

---

### 4.2 切换页面后消息丢失（Assistant 消息没有持久化）

**问题**：切换到知识库页面再切回聊天，历史会话只剩用户消息，assistant 回复全丢了。

**根因**：`pipeline.py` 的 `_stage_load_memory` 只调用了 `self._memory.append(user_msg)`，流式输出完成后没有保存 assistant 消息。

**解决**：在 `_stream_rag_response` 和 `_stream_system_only` 中收集完整的流式输出文本，完成后调用 `self._memory.append(assistant_msg)`。

```python
# 流式输出同时收集完整文本
full_response = ""
async for token in self._llm.stream_chat(request):
    await ctx.callback.on_content(token)
    full_response += token
# 保存到记忆
if full_response:
    self._memory.append(ctx.conversation_id, ChatMessage.assistant(full_response))
```

---

### 4.3 日志格式化参数顺序错误

**问题**：启动时偶发 `TypeError: %d format: a real number is required, not str`。

**根因**：`memory.py` 的 `_load()` 中 logger 参数顺序写反：`logger.info("已从 %s 加载 %d 个对话", len(), path)` → `%s` 收到了整数，`%d` 收到了字符串。

**解决**：交换参数顺序为 `logger.info("已从 %s 加载 %d 个对话", path, len())`。

---

## 五、前端与用户体验层

### 5.1 文档预览（PDF/图片/Markdown/CSV）

**问题**：上传文档后无法在线预览内容，用户不知道文档是否被正确解析。

**解决**：实现通用的 `DocumentPreview` 组件，根据文件类型自动选择渲染方式：

| 文件类型 | 预览方式 |
|---------|---------|
| PDF | iframe 内嵌浏览器原生 PDF 查看器 |
| 图片（PNG/JPG/SVG） | `<img>` 标签 |
| Markdown | react-markdown + remark-gfm 渲染 |
| CSV | 解析为 HTML 表格展示 |
| 代码 | 等宽字体 `<pre>` 展示 |
| 其他 | 下载按钮 |

**后端 API**：`GET /api/ingestion/doc/{doc_id}/content`，根据文件扩展名自动设置 MIME type。

---

### 5.2 知识库详情页显示文档列表 + 删除

**问题**：知识库详情页只显示了分块列表，看不到上传了哪些文档文件。

**解决**：重写 `KbDetailPage`，上部分展示文档列表（文件名、图标、分块数、大小、上传时间），下部分展示分块列表（内容预览、类型标签、启用/禁用开关）。

同时为每个文档添加删除按钮（hover 显示），调用 `DELETE /api/ingestion/doc`。

---

### 5.3 分块启用/禁用

**问题**：无法控制特定分块是否参与检索，低质量分块会影响回答准确性。

**解决**：在 ChromaDB metadata 中增加 `enabled` 字段，检索时添加 `where={"enabled": True}` 过滤条件。前端在知识库详情页为每个分块提供开关按钮。

```python
# 检索时过滤已禁用的分块
base_filter = {"$or": [{"enabled": True}, {"enabled": {"$exists": False}}]}
```

**涉及文件**：
- `backend/app/core/vector_store.py` — `list_chunks()` + `toggle_chunk()` + 检索过滤
- `backend/app/api/knowledge.py` — `PUT toggle` 端点
- `frontend/src/pages/admin/KbDetailPage.tsx` — 分块列表 + 开关 UI

---

## 六、PDF 解析与 OCR

### 6.1 中文 PDF 文本提取失败

**问题**：上传"电子发票 deal_aisinoTicketView.pdf"和"人工智能创新创业大赛排名第四+10分.pdf"到知识库后，系统无法识别内容，分块数量极低（1-2 个块），且提取到的中文全是乱码。

**根因**：中国政务/发票/学校系统生成的 PDF 使用了**非标准字体编码**。这些 PDF 文件内嵌了自定义字体，其 ToUnicode CMap（字符到 Unicode 的映射表）损坏或缺失。导致所有基于文本提取的解析器都无法解码中文：

| 解析器 | 电子发票结果 | 获奖证书结果 |
|--------|------------|------------|
| pdfplumber | 607 字符，中文全为 `��` | 37 字符，乱码 |
| pdfminer.six | 902 字符，中文全为 `��` | 同上 |
| pypdf | 乱码 | 乱码 |
| LlamaIndex SimpleDirectoryReader | 乱码 | 乱码 |

能提取到的只有数字和字母（发票号 `032002300711`、金额等），中文内容完全不可用。

**这不是解析器 bug，是 PDF 生成时的编码缺陷。**

### 解决：5 层回退 + PaddleOCR 云服务

**5 层 PDF 解析回退链路**：

```
pdfplumber → pdfminer.six → pypdf → LlamaIndex → PaddleOCR 云 API
```

每层按**中文字符数量**自动评分，选最佳结果。当所有文本提取方法均无法获取足够中文内容时（< 阈值），系统自动调用 PaddleOCR 云服务进行 OCR 识别。

**OCR 调用流程**（异步作业模式）：
```
PDF → PyMuPDF渲染图片 → POST jobs提交作业 → polling轮询状态
→ GET JSONL下载结果 → 提取layoutParsingResults[].markdown.text → 分块入库
```

**关键代码**：
- OCR 配置模型：`backend/app/config.py` → `OCRConfig`
- OCR 调用逻辑：`backend/app/ingestion/parsers.py` → `LlamaIndexParser._try_ocr()`
- PDF 渲染图片：使用 `PyMuPDF (fitz)`，无需安装 poppler
- 配置传递：`backend/app/main.py` → `LlamaIndexParser.set_ocr_config()`

**API 调试关键发现**（面试可讲的踩坑经历）：
1. PaddleOCR v3 API 语法变更，需改用 v2 版本
2. AI Studio 返回 500 时不是代码问题，是模型未部署
3. Auth header 格式是 `Bearer {token}` 不是 `token {token}`
4. 作业提交用 multipart form-data，而非 base64 JSON
5. OCR 结果在 `layoutParsingResults[].markdown.text`，需要解析多层 JSON/JSONL 结构

---

## 七、表尾字段检索优化（已解决）

### 7.1 OCR 识别成功但表尾字段检索不到

详见 [问题 3.3](#33-ocr-识别成功但表尾字段检索不到)。

**三种方案**：
| 方案 | 思路 | 改动范围 |
|------|------|---------|
| A 分块合并 | ChunkPacker 检测表格后的短文本行，合并到表格块 | `block_aware.py` |
| B 上下文窗口 | 检索时附带相邻 chunk 的前后 50 字 | `retrieval/engine.py` |
| C OCR 后处理 | OCR 结果进入分块前，正则合并表格与后续字段 | `parsers.py` |

---

## 总结：面试讲述主线

> "我独立开发了一个企业级 RAG 智能问答系统，从零搭建到上线经历了多个技术挑战："

| 阶段 | 关键挑战 | 解决方案 |
|------|---------|---------|
| **架构** | 前后端混在一起 | 前台 / 后台分离，AdminLayout |
| **文档** | 中文 PDF 乱码 | 5 层解析回退 + PaddleOCR 云 API |
| **检索** | 置信度超 100% | CrossEncoder logits → sigmoid 归一化 |
| **检索** | 知识库选择器失效 | 用户指定优先于意图路由 |
| **分块** | 表尾字段检索不到 | OCR 后处理正则合并 `_merge_table_footers()` |
| **会话** | 无标题 / 消息丢失 | LLM 自动标题 + assistant 消息持久化 |
| **运维** | 重复上传浪费存储 | MD5 内容去重 |
| **可观测** | 无法调试检索质量 | Pipeline 自动埋点 + 后台瀑布图 |
| **体验** | 无法预览文档 / 管理分块 | 文档预览组件 + 分块启用/禁用 |

### 现象

上传"电子发票 deal_aisinoTicketView.pdf"和"人工智能创新创业大赛排名第四+10分.pdf"到知识库后，系统无法识别内容，分块数量极低（1-2 个块），且提取到的中文全是乱码。

### 根因

中国政务/发票/学校系统生成的 PDF 使用了**非标准字体编码**。这些 PDF 文件内嵌了自定义字体，其 ToUnicode CMap（字符到 Unicode 的映射表）损坏或缺失。导致所有基于文本提取的解析器都无法解码中文：

| 解析器 | 电子发票结果 | 获奖证书结果 |
|--------|------------|------------|
| pdfplumber | 607 字符，中文全为 `��` | 37 字符，乱码 |
| pdfminer.six | 902 字符，中文全为 `��` | 同上 |
| pypdf | 乱码 | 乱码 |
| LlamaIndex SimpleDirectoryReader | 乱码 | 乱码 |

能提取到的只有数字和字母（发票号 `032002300711`、金额等），中文内容完全不可用。

**这不是解析器 bug，是 PDF 生成时的编码缺陷。**

### 解决方案：PaddleOCR 云服务

已实现 **5 层 PDF 解析回退链路**：

```
pdfplumber → pdfminer.six → pypdf → LlamaIndex → PaddleOCR 云 API
```

当所有文本提取方法均无法获取足够中文内容时，系统自动调用 PaddleOCR 云服务进行 OCR 识别。

**配置方式**（`backend/config.yaml`）：

```yaml
ocr:
  api_url: "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
  api_token: "your-token-here"
  model: "PaddleOCR-VL-1.6"
```

**OCR 调用流程**：

```
PDF 文件 → 提交作业(POST jobs) → 轮询状态(GET jobs/{id}) → 下载 JSONL 结果 → 提取 Markdown 文本 → 分块入库
```

**关键代码**：
- OCR 配置模型：`backend/app/config.py` → `OCRConfig`
- OCR 调用逻辑：`backend/app/ingestion/parsers.py` → `LlamaIndexParser._try_ocr()`
- PDF 渲染图片：使用 `PyMuPDF (fitz)`，无需安装 poppler
- 配置传递：`backend/app/main.py` → `LlamaIndexParser.set_ocr_config()`

**注意**：PaddleOCR AI Studio 免费额度为每日 1000 次。Token 需在 AI Studio 控制台生成，模型部署后需手动点击"启动服务"。

---

## 问题二：OCR 识别成功但部分字段检索不到

### 现象

电子发票通过 OCR 完整识别了 2921 字符内容，包括：
- 发票号码：38810685 ✓
- 购买方：江苏科技大学 ✓
- 销售方：东南大学 ✓
- 纳税人识别号 ✓
- 金额 ✓

但以下字段查询不到：
- **收款人：蔡翔** ✗
- **复核：李晶** ✗
- **开票人：朱韵洁** ✗

### 根因分析

#### 问题不在 OCR

OCR 输出原始 Markdown 文件（`D:/ocr_invoice_result.md`）显示 **所有字段均已正确识别**：

```markdown
# OCR 输出结构

┌─ 第 20 行 ──────────────────────────────────────┐
│ <table>                                         │
│   购买方 │ 江苏科技大学 / 12320000466007159D     │
│   销售方 │ 东南大学 / 12100000466006770Q         │
│   货物   │ 教育辅助服务*报名费  ¥300.00         │
│   ... (完整的发票表格数据)                       │
│ </table>                                        │
└─────────────────────────────────────────────────┘
┌─ 第 22-26 行 ──────────────────────────────────┐
│ 收款人：蔡翔                                     │
│ 复核：李晶                                       │
│ 开票人：朱韵洁                                   │
└─────────────────────────────────────────────────┘
┌─ 第 28-31 行 ──────────────────────────────────┐
│ [印章图片 HTML]                                  │
│ 销售方：（章）发票专用章                         │
└─────────────────────────────────────────────────┘
```

#### 问题在分块

当前使用 `structure_aware`（结构感知分块），它将 2921 字符的 OCR 输出**按结构边界拆成了 2 个块**：

| 块 | 内容 | 大小 |
|----|------|------|
| Chunk 1 | 完整 HTML 表格（购买方、销售方、货物、金额等） | ~2500 字 |
| Chunk 2 | 收款人+复核+开票人+印章图片+销售方章 | ~400 字 |

#### 问题在检索

当用户问"收款人是谁"：
1. **向量检索**：Chunk 2 包含"收款人：蔡翔"，embedding 与"收款人是谁"有相似度
2. **关键词检索**：BM25 同样能匹配"收款人"
3. **但 Chunk 2 内容稀疏**（400 字中夹杂了大量图片 HTML 标签和印章信息），语义信号弱
4. **重排序阶段**：CrossEncoder 模型比较 `query + Chunk 1` vs `query + Chunk 2`，Chunk 1 因包含大量发票关键信息（金额、税务、公司名）得分更高
5. **LLM 只拿到 Chunk 1**，而 Chunk 1 中没有收款人信息 → 回答"查不到"

```
用户问"收款人是谁"
  → 多通道检索
    → Chunk 2 被找到（包含"收款人：蔡翔"）
    → Chunk 1 也被找到（包含发票完整信息，语义更丰富）
  → RRF 融合
    → Chunk 1 rank=1, Chunk 2 rank=3
  → 重排序（sigmoid 归一化）
    → Chunk 1 score=0.92, Chunk 2 score=0.71
  → LLM 看到: [Chunk 1, Chunk 2, ...]
    → 但 Chunk 1 在前且信息量大，LLM 倾向用 Chunk 1 回答
    → Chunk 1 没有收款人 → "查不到"
```

### ✅ 解决方案：OCR 后处理表尾合并（已实现）

**选择方案 C**（OCR 后处理合并），改动最小，只影响解析层。

在 `backend/app/ingestion/parsers.py` 的 `LlamaIndexParser` 中新增 `_merge_table_footers()` 静态方法：

```python
@staticmethod
def _merge_table_footers(text: str) -> str:
    """将 HTML/Markdown 表格后紧跟的短字段行合并到表格末尾"""
    pattern = re.compile(
        r'(</table>)\s*\n\s*'
        r'((?:[一-鿿\w]+[：:][^\n]{1,30}\s*\n?\s*)+)',
        re.MULTILINE,
    )
    def _merge(m):
        table_end = m.group(1)
        fields = re.sub(r'\n\s*\n', '\n', m.group(2).strip())
        return f'{table_end}\n\n{fields}'
    return pattern.sub(_merge, text)
```

**处理效果**（电子发票）：
```
修复前: </table>\n\n收款人：蔡翔\n\n复核：李晶\n\n开票人：朱韵洁
        → 结构感知分块识别为 4 个独立段落，拆成 2 个块

修复后: </table>\n\n收款人：蔡翔\n复核：李晶\n开票人：朱韵洁
        → 合并为 1 个紧凑段落，和表格一起进入同一个块
```

**调用点**：
- `_try_ocr()` 返回前（OCR 路径）
- `_extract_text()` PDF 选最佳方法后（非 OCR 路径）

**备选方案（未采用）**：
- 方案 A（Block-Aware 分块优化）：改动深，需要修改 ChunkPacker 打包逻辑
- 方案 B（上下文窗口）：改动小，但会给 LLM 冗余信息

---

## 相关文件清单

| 文件 | 涉及问题 |
|------|---------|
| `backend/app/ingestion/parsers.py` | PDF 解析回退链路 + OCR 调用 + `_merge_table_footers()` |
| `backend/app/core/chunking/block_aware.py` | Block-Aware 智能分块（表尾字段拆分根因）+ `_is_tail_fields()` 强制合并（2026-07-16） |
| `backend/app/core/chunking/structure_aware.py` | 结构感知分块（表尾字段拆分根因） |
| `backend/app/core/retrieval/rerank.py` | 重排序 sigmoid 分数修复 |
| `backend/app/core/vector_store.py` | ChromaDB 中文命名 + 分块启用/禁用 |
| `backend/app/config.py` | OCR 配置模型 |
| `backend/config.yaml` | OCR API 凭证 |
| `D:/ocr_invoice_result.md` | 电子发票完整 OCR 输出参考 |

## 当前状态

| 问题 | 状态 | 方案 |
|------|------|------|
| 中文 PDF 文本提取失败 | ✅ 已解决 | 5 层解析回退 + PaddleOCR 云 API |
| 重排序分数超过 100% | ✅ 已解决 | CrossEncoder logits → sigmoid 归一化 |
| 表尾字段检索不到 | ✅ 已解决 | `_merge_table_footers()` 正则合并 + `_is_tail_fields()` 强制合并 |

---

## 八、框架迁移引入的 Bug（2026-07-16）

> 背景：`refactor/framework-migration` 分支将手写代码替换为 LangChain / LlamaIndex 框架实现，过程中引入以下 Bug。

---

### 8.1 重启后历史会话丢失

**现象**：关闭后端和前端，重新启动后，侧边栏的历史会话全部消失。但磁盘上 `storage/conversations/` 目录中的 JSON 文件仍然存在且内容完整。

**根因**：`memory.py` 的 `append()` 方法调用 `_save_conv()`，`_save_conv()` 内通过 `mem.get()` 从 LlamaIndex `ChatSummaryMemoryBuffer` 读取消息写回 JSON。但 Memory 实例是懒加载的（`_get_or_create_memory` 只在 `load_history()` / `save_exchange()` 时调用），`append()` 时 Memory 可能还没创建 → `mem.get()` 返回空列表 → JSON 文件的 `messages` 字段被空数组覆盖。

```
用户发消息 → append(user_msg)
  → _save_conv()
    → mem = self._memories.get(conv_id)  # 懒加载，可能为 None
    → mem.get() → []                     # 空
    → data["messages"] = []              # 💥 覆盖了旧的 12 条消息！
    → json.dump(data)                    # 写入磁盘
```

**解决**：`append()` 改为调用 `_append_message_to_file()`，直接读取 JSON 文件追加消息，不再经过 Memory 实例。`_save_conv()` 增加保护：Memory 未创建或消息为空时不覆盖 JSON 中已有的 `messages` 字段。

**涉及文件**：[backend/app/core/memory.py](backend/app/core/memory.py)

**关键改动**：
```python
# append() 改用追加模式
def append(self, conversation_id, message):
    ...
    self._append_message_to_file(conversation_id, message)  # 直接追加入 JSON

# _save_conv() 加条件保护
if mem:
    li_messages = mem.get()
    if li_messages:          # 🔧 关键：只在有消息时才覆盖
        data["messages"] = [...]
```

---

### 8.2 向量搜索报 `'dict' object has no attribute 'condition'`

**现象**：上传文档后的 RAG 对话中，每次检索都报错：

```
WARNING app.core.vector_store: 知识库 '公司资料' 搜索失败: 'dict' object has no attribute 'condition'
```

**根因**：`llama-index-vector-stores-chroma` 从 0.2.x 升级到 0.3.0 后，`VectorStoreQuery.filters` 参数不再接受原生 Python dict（ChromaDB 的 `where` 格式），要求使用 `MetadataFilters` 对象。代码传入了 `{"$or": [{"enabled": True}, ...]}` 导致内部访问 `.condition` 属性时报错。

**解决**：`search()` 方法改为直接使用 ChromaDB 原生的 `collection.query()` 方法，绕过 LlamaIndex 的 `VectorStoreQuery` 封装。原生 API 接受 dict 格式的 `where` 参数，无需转换。新增 `_chroma_result_to_chunks()` 方法处理 ChromaDB 原生返回格式。

**涉及文件**：[backend/app/core/vector_store.py](backend/app/core/vector_store.py)

**关键改动**：
```python
# 修复前: 走 LlamaIndex VectorStoreQuery（0.3.x 不再接受 dict filter）
query = VectorStoreQuery(query_embedding=..., filters={"$or": [...]})
result = store.query(query)  # ❌ 'dict' object has no attribute 'condition'

# 修复后: 走 ChromaDB 原生 collection.query()
result = collection.query(
    query_embeddings=[query_embedding],
    n_results=top_k,
    where={"$or": [...]},   # ✅ 原生 ChromaDB 接受 dict
    include=["documents", "metadatas", "distances"],
)
```

---

### 8.3 OCR 真实文本被乱码 PDF "打败"

**现象**：重新上传电子发票 PDF 后，日志显示：

```
OCR API 提取 PDF: 2917 字符, 187 中文字符        ← OCR 真实文本
PDF 提取选用 pdfplumber: 607 字符, 203 中文字符    ← 💥 乱码但中文字数更多！
```

最终选用了 pdfplumber（607 字、仅 2 个 chunk），表尾字段完全未包含在结果中。Agent 依然回答"查不到收款人、复核、开票人信息"。

**根因**：`_extract_text()` 的选择逻辑按中文字符数排序。电子发票 PDF 使用非标准字体编码，pdfplumber 读取到的字符虽然是乱码，但其 Unicode 码点恰好落在 `一-鿿`（U+4E00-U+9FFF）范围内，被误判为"中文"。203 个假中文 > 187 个真中文 → pdfplumber 胜出。

**解决**：增加 **OCR 优先策略**：当 OCR 方法产生 >500 总字符的结果时，直接选用 OCR，不再参与中文字数竞赛。OCR 是基于图像识别的，输出的文本一定是真实可读的；而 pdfplumber/pdfminer 等文本提取方法对非标准字体 PDF 会产生乱码。

**涉及文件**：[backend/app/ingestion/parsers.py](backend/app/ingestion/parsers.py)

**关键改动**：
```python
# 修复前: 纯中文计数竞赛
results.sort(key=lambda x: x[2], reverse=True)  # 按中文字数
best = results[0]

# 修复后: OCR 优先（>500 字符时）
ocr_results = [r for r in results if r[0] == "ocr"]
if ocr_results and ocr_results[0][3] > 500:
    best = ocr_results[0]  # ✅ OCR 的真实文本直接采用
else:
    results.sort(key=lambda x: x[2], reverse=True)  # 兜底：中文字数竞赛
    best = results[0]
```

---

### 8.4 表尾字段检索不到（回归）

**现象**：OCR 正确识别了 2917 字符（包括"收款人：蔡翔"、"复核：李晶"、"开票人：朱韵洁"），`_merge_table_footers()` 也正确合并了表尾段落到一起，但 Agent 询问"收款人是谁"时仍回答找不到。

**根因**：问题不在解析层而在分块层。`_merge_table_footers()` 将 3 个表尾字段合并成 1 个段落（~50 字），但这个短段落经过 `ChunkPacker._merge_small()` 时，前一个 chunk（表格正文）已经接近 `max_chars=512`，无法合并。表尾字段成为独立的小 chunk，语义信号弱，Cross-Encoder 重排序得分低，最终被挤出 `top_k`，LLM 看不到。

```
合并后的段落: "收款人：蔡翔\n复核：李晶\n开票人：朱韵洁" (50字)
  → ChunkPacker: 前一个chunk(表格) = 500字, 合并 = 550 > 512 ❌
  → 独立成 chunk
  → 检索: 向量相似度低 + Cross-Encoder 排名低 → 掉出 top_k
```

**解决**：在 `ChunkPacker` 中新增 `_is_tail_fields()` 方法，检测"包含 `key：value` 字段模式的短段落（≤120字）"，匹配时即使超出 `max_chars` 也强制合并到前一个 chunk。

**涉及文件**：[backend/app/core/chunking/block_aware.py](backend/app/core/chunking/block_aware.py)

**关键改动**：
```python
# _merge_small() 中新增:
if self._is_tail_fields(chunk):
    # 表尾字段：即使超限也强制合并
    last.content += "\n" + chunk.content
    continue

# 新增检测方法:
@staticmethod
def _is_tail_fields(chunk) -> bool:
    if chunk.block_type not in ("PARAGRAPH", "STRUCTURE_AWARE"):
        return False
    text = chunk.content.strip()
    if len(text) > 120:
        return False
    fields = re.findall(r'[一-鿿\w]+[：:]\s*\S+', text)
    return len(fields) >= 1
```

---

### 8.5 `_merge_table_footers` 只匹配 HTML 表格格式

**现象**：`_merge_table_footers()` 的正则只匹配 `</table>` HTML 标签后的短字段。如果 PaddleOCR 输出的是 Markdown 格式表格（`| xxx | xxx |`），表尾字段不会被合并。

**根因**：PaddleOCR API 的输出格式可能变化——有时输出 HTML `<table>` 标签，有时输出 Markdown `| col | col |` 表格。原正则只处理了 HTML 格式。

**解决**：增加 Markdown 表格尾部匹配模式。`_merge_table_footers()` 使用两个正则先后处理 HTML 和 Markdown 两种格式。

**涉及文件**：[backend/app/ingestion/parsers.py](backend/app/ingestion/parsers.py)

**关键改动**：
```python
# 新增 Markdown 表格尾部匹配
md_pattern = re.compile(
    r'(^\|.+\|\s*$)\s*\n\s*'        # Markdown 表格行（以 | 开头结尾）
    r'((?:[一-鿿\w]+[：:][^\n]{1,30}\s*\n?\s*)+)',  # 短字段行
    re.MULTILINE,
)
text = html_pattern.sub(_merge, text)
text = md_pattern.sub(_merge, text)    # 双重处理
```

---

### 8.6 LangChain Memory 迁移到 LangGraph — 改用 LlamaIndex

**背景**：重构时将 `memory.py` 从手写实现改为 LangChain `ConversationSummaryBufferMemory`。但 LangChain 已将 `langchain.memory` 模块标记为 deprecated，迁移到了 `langgraph`。继续使用 LangChain 会产生额外的依赖和兼容性问题。

**解决**：改用 LlamaIndex 的 `ChatSummaryMemoryBuffer`，功能等价：
- 滑动窗口截断 → `token_limit` 参数
- LLM 摘要压缩 → 内置自动触发
- 消息管理 → `mem.put()` / `mem.get()` API

**涉及文件**：[backend/app/core/memory.py](backend/app/core/memory.py)

**关键改动**：
```python
# LangChain（已废弃）
from langchain.memory import ConversationSummaryBufferMemory
from langchain_openai import ChatOpenAI
mem = ConversationSummaryBufferMemory(llm=ChatOpenAI(...))

# LlamaIndex（替代方案）
from llama_index.core.memory import ChatSummaryMemoryBuffer
mem = ChatSummaryMemoryBuffer.from_defaults(llm=llm_client._llm, token_limit=...)
```

---

## 九、2026-07-16 Bug 修复总结

| # | Bug | 根因 | 修复方案 | 涉及文件 |
|---|-----|------|---------|---------|
| 8.1 | 重启后历史会话丢失 | `append()` 通过空 Memory 写回 JSON，覆盖已有消息 | 改为 `_append_message_to_file()` 直接追加 | `memory.py` |
| 8.2 | 向量搜索 condition 报错 | llama-index 0.3.x `VectorStoreQuery.filters` 不再接受 dict | 改用 ChromaDB 原生 `collection.query()` | `vector_store.py` |
| 8.3 | OCR 真实文本被乱码打败 | 中文字数排序被乱码 PDF 的"假中文"欺骗 | OCR 总字符 >500 时优先选用 | `parsers.py` |
| 8.4 | 表尾字段检索不到（回归） | ChunkPacker 拒绝合并超限的短字段 chunk | `_is_tail_fields()` 检测并强制合并 | `block_aware.py` |
| 8.5 | Markdown 表格尾部不合并 | 正则只匹配 HTML `</table>` | 增加 Markdown 表格模式 | `parsers.py` |
| 8.6 | LangChain memory 废弃 | `langchain.memory` 已迁移到 langgraph | 改用 LlamaIndex `ChatSummaryMemoryBuffer` | `memory.py` |
