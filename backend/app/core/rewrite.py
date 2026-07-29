"""查询改写服务

基于 LLM 的查询改写，支持子问题拆分。
当 LLM 不可用时，回退到简单的标点符号拆分。
"""

from __future__ import annotations

import json
import logging
import re

from app.config import QueryRewriteConfig
from app.core.llm import LLMClient
from app.models.schemas import ChatMessage, ChatRequest, RewriteResult

logger = logging.getLogger(__name__)


class QueryRewriteService:
    """查询改写服务

    处理阶段:
        1. （可选）基于 LLM 的改写 + 子问题分解
        2. 回退：基于规则的标点符号拆分
    """

    SYSTEM_PROMPT = """你是一个专业的 RAG 查询改写助手。你的任务是将用户问题改写成**更利于向量检索**的形式。

### 改写规则

1. **消解指代**：将"这个"、"那个"、"他"、"它"、"该方案"等模糊指代，根据对话历史还原为具体名称。
2. **去除口语杂质**：去掉"能告诉我"、"我想知道"、"请问"、"关于"等对检索无意义的前缀词，保留核心查询意图。
3. **补充关键信息**：将缩写、简称、模糊表述补充完整。例如"RAG"写成"RAG检索增强生成"，"GDP"写成"GDP国内生产总值"。
4. **检索友好化**：改写后的文本应包含具体的技术名词、产品名、领域术语等有区分度的关键词，方便向量检索匹配。

### 拆分子问题规则

- 如果用户问题涉及多个独立方面，拆成多个子问题，每个子问题聚焦一个具体角度。
- 子问题数量建议 1~3 个，不宜过多。
- 如果问题单一明确，子问题列表只包含改写后的问题本身。

### 输出格式

请以 JSON 格式输出，不要输出任何额外内容：
{"rewrite": "改写后的问题", "sub_questions": ["子问题1", "子问题2", ...]}

### 示例

用户：能告诉我什么是RAG吗？它和传统搜索有什么区别？
输出：{"rewrite": "RAG检索增强生成的定义及其与传统搜索的区别", "sub_questions": ["什么是RAG？", "RAG和传统搜索有什么区别？"]}

用户：那个用注意力机制的方案效果怎么样
对话历史：用户：帮我找一些目标检测的论文
输出：{"rewrite": "注意力机制方法在目标检测任务上的实验效果", "sub_questions": ["该方法相比基线模型提升了多少？", "在哪些数据集上进行了测试？", "注意力机制是如何设计的？"]}

用户：Yifan Yang 那篇论文的主要方法
对话历史：用户：查找高频信息辅助跨域目标检测的论文
输出：{"rewrite": "High-Frequency Information Supported Domain Adaptation for Cross-Domain Object Detection 的核心算法设计与创新点", "sub_questions": ["该方法如何利用高频信息辅助跨域目标检测？", "算法的网络结构和核心创新是什么？", "该方法在哪些数据集上进行了验证？"]}

用户：今天天气怎么样
输出：{"rewrite": "今天天气怎么样", "sub_questions": ["今天天气怎么样"]}"""

    def __init__(
        self,
        llm: LLMClient,
        config: QueryRewriteConfig | None = None,
    ):
        """初始化查询改写服务"""
        self._llm = llm
        self._enabled = config.enabled if config else True

    async def rewrite_with_split(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
    ) -> RewriteResult:
        """改写问题并拆分为子问题"""
        if not self._enabled:
            normalized = self._normalize(question)
            subs = self._rule_based_split(normalized)
            return RewriteResult(rewritten_question=normalized, sub_questions=subs)

        try:
            return await self._llm_rewrite(question, history or [])
        except Exception as e:
            logger.warning("LLM 改写失败，回退到基于规则的拆分: %s", e)
            normalized = self._normalize(question)
            subs = self._rule_based_split(normalized)
            return RewriteResult(rewritten_question=normalized, sub_questions=subs)

    async def _llm_rewrite(
        self,
        question: str,
        history: list[ChatMessage],
    ) -> RewriteResult:
        """调用 LLM 进行改写 + 拆分"""
        messages: list[ChatMessage] = [
            ChatMessage.system(self.SYSTEM_PROMPT),
        ]

        # 添加最近的对话历史（最近约 2 轮）
        recent = [m for m in history if m.role in ("user", "assistant")][-4:]
        messages.extend(recent)

        messages.append(ChatMessage.user(question))

        request = ChatRequest(
            messages=messages,
            temperature=0.1,
            top_p=0.3,
            max_tokens=1024,
        )

        raw = await self._llm.chat(request)
        parsed = self._parse_response(raw)

        if parsed:
            logger.info("查询已改写: %s → %s (子问题数: %d)",
                        question, parsed.rewritten_question, len(parsed.sub_questions))
            return parsed

        # 解析失败 —— 回退
        normalized = self._normalize(question)
        subs = self._rule_based_split(normalized)
        return RewriteResult(rewritten_question=normalized, sub_questions=subs)

    def _parse_response(self, raw: str) -> RewriteResult | None:
        """解析 LLM 的 JSON 响应"""
        try:
            # 去除 Markdown 代码块标记
            cleaned = self._strip_markdown_fence(raw)

            data = json.loads(cleaned)
            rewrite = data.get("rewrite", "").strip()
            subs = data.get("sub_questions", [])

            if not rewrite:
                return None

            subs = [s.strip() for s in subs if s.strip()]
            if not subs:
                subs = [rewrite]

            return RewriteResult(rewritten_question=rewrite, sub_questions=subs)

        except (json.JSONDecodeError, KeyError) as e:
            logger.debug("无法解析改写响应: %s", e)
            return None

    @staticmethod
    def _rule_based_split(question: str) -> list[str]:
        """回退方案：基于标点符号拆分"""
        parts = re.split(r"[?？。；;\\n]+", question)
        parts = [p.strip() for p in parts if p.strip()]

        if not parts:
            return [question]

        # 确保每个子问题以问号结尾
        result = []
        for p in parts:
            if not p.endswith("？") and not p.endswith("?"):
                p += "？"
            result.append(p)

        return result

    @staticmethod
    def _normalize(question: str) -> str:
        """基本规范化"""
        return question.strip()

    @staticmethod
    def _strip_markdown_fence(text: str) -> str:
        """去除 ```json ... ``` 代码块标记"""
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()


class HyDe:
    """Hypothetical Document Embeddings —— 假设文档嵌入生成器

    核心思想：用 LLM 生成一段假设性回答文档，embedding 后用这个"长文本"去检索，
    而非用用户的短查询。因为假设文档包含了方法/技术描述等丰富语义，
    更容易与目标 chunk 的 embedding 匹配。

    典型场景：
      用户："Yifan Yang 那篇论文的主要方法"
      → HyDe 生成一段 100-200 字的假设回答（含方法描述、创新点、实验角度）
      → embed(HyDe) → 检索 → 命中方法部分 chunk（而非摘要 chunk）
    """

    HYDE_PROMPT = """你是一个文档生成助手。根据用户的问题，生成一段 100-200 字的假设性回答文档。

要求：
- 内容要具体，包含技术名词、算法名称、方法描述等有区分度的关键词
- 覆盖"方法是什么"、"创新点在哪"、"怎么做的"三个角度
- 允许合理虚构细节（如具体的实现步骤、模块名称、数据集名称等），
  目的是生成与真实文档语义相似的文本，不是保证事实正确
- 直接输出文本，不要添加任何注释、说明或格式标记
- 不要以"以下是一段"、"基于问题"等开头，直接写文档内容"""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    async def generate(self, question: str) -> str:
        """根据问题生成假设性文档

        Args:
            question: 改写后的用户问题（rewritten_question）

        Returns:
            假设文档文本（纯文本，100-200 字），
            生成失败时返回原始问题（退化）
        """
        if not question or not question.strip():
            return question

        try:
            messages = [
                ChatMessage.system(self.HYDE_PROMPT),
                ChatMessage.user(question),
            ]
            request = ChatRequest(
                messages=messages,
                temperature=0.3,      # 适度随机，产生丰富的技术描述
                top_p=0.5,
                max_tokens=512,
            )
            hyde_doc = await self._llm.chat(request)
            hyde_doc = hyde_doc.strip()
            if len(hyde_doc) < 20:
                logger.warning("HyDE 生成文本过短 (%d 字符)，使用原始问题", len(hyde_doc))
                return question
            logger.info("HyDE 生成: %d 字符 — %s", len(hyde_doc), hyde_doc[:80])
            return hyde_doc
        except Exception as e:
            logger.warning("HyDE 生成失败，回退到原始问题: %s", e)
            return question
