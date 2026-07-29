# RAGent 项目 Bad Case 与解决方案

> 只记录当前项目（Milvus Lite + SQLite + DeepSeek）中仍有实际意义的 Bad Case，
> 按工程重要性从高到低排列。ChromaDB 专有问题已移除。

---

## 一、数据入口（PDF 解析与 OCR）— 最影响"内容能不能进来"

### 1.1 中文 PDF 文本提取失败

**现象**：上传中文 PDF（电子发票、获奖证书等）后，系统无法识别内容，分块数量极低（1-2 个块），提取到的中文全是乱码。

**根因**：中国政务/发票/学校系统生成的 PDF 使用非标准字体编码，ToUnicode CMap 损坏或缺失。所有文本提取器（pdfplumber/pdfminer/pypdf/LlamaIndex）都无法解码中文。

**解决**：实现 5 层 PDF 解析回退链路 + PaddleOCR 云 API 兜底。每层按中文字符数量自动评分，文本提取全部失败时自动调用 OCR。

---

### 1.2 OCR 真实文本被乱码 PDF "打败"

**现象**：日志显示 OCR 提取了 2917 字符（187 个真中文），但最终选了 pdfplumber 的 607 字符（203 个假中文）。表尾字段完全未包含在结果中。

**根因**：选优逻辑按中文字数排序。乱码 PDF 的 Unicode 码点恰好落在中文字符范围内，被误判为"中文"。203 个假中文 > 187 个真中文。

**解决**：OCR 优先策略——当 OCR 产生 >500 总字符的结果时，直接选用，不再参与中文字数竞赛。

---

### 1.3 OCR 轮询阻塞事件循环 + Milvus 断连

**现象**：上传 PDF 触发 OCR 云 API 后，整个服务卡死 5 分钟，其他 API 全部不响应。OCR 完成后 Milvus insert 卡死，文档未入库。

**根因**（双重）：
- `_try_ocr()` 的 `for _ in range(60): time.sleep(5)` 同步阻塞事件循环
- OCR 阻塞期间 Milvus gRPC keepalive ping 堆积，服务端断开连接，insert 永远等不到响应

**解决**：
- OCR 轮询：`time.sleep(5)` → `await asyncio.sleep(5)` + httpx.AsyncClient，调用链全线 async
- Milvus 断连：`_get_client()` 每次调用前轻量探测（list_collections），断开自动重建

---

### 1.4 OCR 表尾字段检索不到

**现象**：电子发票通过 OCR 完整识别了 2921 字符，但"收款人：蔡翔"、"复核：李晶"、"开票人：朱韵洁"查询不到。

**根因**：OCR 输出的表格和表尾字段被拆成 2 个 chunk，表尾 chunk 内容稀疏（400 字含 HTML 标签），Cross-Encoder 重排序得分低，被挤出 top_k。

**解决**：`_merge_table_footers()` 正则检测 `</table>` / Markdown 表格后的短字段行，合并到表格末尾。

**回归修复**（1.4.1）：合并后的表尾段落（~50 字）经过 ChunkPacker 时，前一个 chunk 已达 max_chars 无法合并，成为独立小 chunk 再次丢失。在 ChunkPacker 中新增 `_is_tail_fields()`，匹配时即使超出 max_chars 也强制合并。

**回归修复**（1.4.2）：`_merge_table_footers()` 只匹配 HTML `<table>` 标签，PaddleOCR 输出 Markdown 表格时尾部不合并。增加 Markdown 表格匹配模式，双重处理。

---

## 二、检索精度（Query → Chunk）— 影响"能不能找到对的"

### 2.1 语义递归分块（替换 structure_aware）

**现象**：论文被切成孤立 chunk，方法部分被分到 3-4 个 chunk 中，检索只命中其中一个，LLM 拿到碎片信息。

**参考**：Datawhale All-in-RAG 第二章第二节 — 文本分块

**解决**：新建 `SemanticRecursiveChunker`，三层分块策略：
- 第一层：按标题检测章节（"方法"、"实验"、"结论"）
- 第二层：章节内递归字符分块，分隔符优先：段落 → 句子 → 分句 → 逗号
- 第三层：建立关联，每个 chunk 存 section_id + chunk_order，检索时据此做 Section 扩展

**对比**：

| | 旧策略 structure_aware | 新策略 semantic_recursive |
|--|--|--|
| 边界检测 | Markdown 标题 | 标题 + 章节关键词匹配 |
| 切分方式 | 固定 1400 chars | 递归字符（中文感知分隔符） |
| chunk 大小 | 700-1800 chars 不等 | 400-600 chars 统一 |
| 关联信息 | 无 | section_id + chunk_order |

---

### 2.2 Section 关联检索

**现象**：chunk 间无关联，找到 A 但找不到同章节的 B 和 C，LLM 看到碎片。

**参考**：Datawhale All-in-RAG 第三章第五节 — 结构化索引

**解决**：`_expand_by_section()` 在检索后自动扩展——统计各 section 命中数，取命中最多的 section，查询 Milvus 拉取其全部 chunk，合并去重后送入 LLM。section_id 是轻量标量字段，扩展查询成本极低。

---

### 2.3 HyDE 假设文档嵌入

**现象**：短查询（如"Yifan Yang 的方法"）的 embedding 离摘要 chunk 近、离方法 chunk 远，语义鸿沟导致检索偏差。

**参考**：Datawhale All-in-RAG 第四章第四节

**解决**：新增 `HyDe` 类，用 LLM 生成 100-200 字假设性回答文档（包含方法关键词、技术术语），对其做 embedding 后替代原始查询检索。与 Multi-query 并存：HyDE embedding 检索，原始问题 reranker 排序。

---

### 2.4 查询改写 Prompt 优化

**现象**：用户说"Yifan Yang 那篇论文的主要方法"，改写结果仍含作者名/标题，检索命中摘要 chunk，方法 chunk 被挤出 top_k。

**根因**：原 System Prompt 只写了"改写得更清晰、更适合检索"，未指导 LLM 做"作者名→主题词扩展"。

**解决**：重写 System Prompt——规则层覆盖消解指代、去除口语杂质、补充关键信息、检索友好化；示例层覆盖技术对比、代指消解、论文查询、兜底四种场景。

---

### 2.5 多路检索（Multi-query）

**现象**：仅用单个改写后的问题检索，覆盖角度不全。

**解决**：`_stage_retrieve` 改为多路检索——主问题 + 每个子问题分别检索，按 chunk ID 去重保留最高分，合并后重新 reranker 精排。

---

### 2.6 重排序分数超过 100%

**现象**：前端来源面板置信度显示 120%、350% 等异常百分比。

**根因**：`CrossEncoder.predict()` 返回的 logits 是未归一化实数，直接赋值给 `chunk.score`。

**解决**：sigmoid 归一化 `1/(1+e^(-x))`，前端加 Math.min 截断。

---

## 三、路由与上下文完整性 — 影响"拿到的是不是对的"

### 3.1 知识库选择器失效

**现象**：前端选择特定知识库后，回答仍然来自全部知识库。

**根因**：`_stage_intent` 使用 embedding 相似度自动匹配知识库，完全忽略用户指定的 kb_names。

**解决**：`StreamChatContext` 增加 `kb_names` 字段，`_stage_intent` 先判断用户是否指定了知识库，指定则直接使用。

---

### 3.2 句子窗口检索 + 元数据过滤

**参考**：Datawhale All-in-RAG 第三章第五节 + 第四章第二节

**句子窗口**：文档切短段（~256 chars），metadata 存前后窗口文本，检索后用窗口文本替换→上下文完整。

**元数据过滤**：chunk 附加 doc_title / doc_authors / doc_year，检索前从查询中提取过滤条件传给 Milvus 的 expr 参数做前置过滤。

**状态**：代码已完成，需重新索引后启用。

---

## 四、会话持久化 — 影响用户体验

### 4.1 重启后历史会话丢失

**现象**：重启后端后，侧边栏历史会话全部消失，但磁盘 JSON 文件存在。

**根因**：`append()` 通过 `_save_conv()` 写回 JSON，但 Memory 懒加载可能为 None → `mem.get()` 返回空列表 → 覆盖已有 messages。

**解决**：`append()` 改为 `_append_message_to_file()` 直接追加写入，绕过 Memory。`_save_conv()` 加保护：Memory 为空时不覆盖已有 messages。

---

### 4.2 切换页面后消息丢失

**现象**：切换到其他页面再切回聊天，历史会话只剩用户消息，assistant 回复全丢了。

**根因**：流式输出完成后没有保存 assistant 消息到 memory。

**解决**：收集完整流式输出文本，完成后调用 `self._memory.append(assistant_msg)`。

---

### 4.3 日志格式化参数顺序错误

**现象**：启动时偶发 `TypeError: %d format: a real number is required, not str`。

**根因**：logger 参数顺序写反。

**解决**：交换参数顺序。

---

## 五、运维与工具链

### 5.1 MD5 去重防止重复上传

**现象**：同一份文档被多次上传到同一知识库，产生重复分块。

**解决**：上传时计算 MD5 → 写入 content_hash → 下次上传前先查 hash，命中则拦截。

---

## 六、待处理事项

| 事项 | 优先级 | 说明 |
|------|--------|------|
| 重新索引旧文档 | 高 | 用新 semantic_recursive 策略重建全部 Milvus 集合 |
| PDF 封面作者名提取 | 中 | 解析器未提取作者名，导致作者名搜索无效 |
| 启用句子窗口 + 元数据过滤 | 低 | 重索引后在 config.yaml 设 enabled: true |
