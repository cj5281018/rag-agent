"""查询改写服务 —— 对应 Java 的 MultiQuestionRewriteService

基于 LLM 的查询改写，支持子问题拆分。
当 LLM 不可用时，回退到简单的标点符号拆分。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.config import QueryRewriteConfig
from app.core.llm import LLMClient
from app.models.schemas import ChatMessage, ChatRequest, RewriteResult

logger = logging.getLogger(__name__)


class QueryRewriteService:
    """查询改写服务 —— 对应 Java 的 MultiQuestionRewriteService

    处理阶段:
        1. （可选）基于 LLM 的改写 + 子问题分解
        2. 回退：基于规则的标点符号拆分
    """

    SYSTEM_PROMPT = """你是一个专业的查询改写助手。你的任务是理解用户的问题，并完成以下两个步骤：

1. **改写**：将用户问题改写得更清晰、更适合检索。如果是模糊的指代，根据对话历史进行消歧。保持问题的完整性，不拆分。

2. **拆分子问题**：如果用户的问题包含多个独立的子问题，将它们拆分成单独的短问题。如果问题只有一个，子问题列表只包含改写后的问题。

请以 JSON 格式输出，不要输出任何额外内容：
{"rewrite": "改写后的问题", "sub_questions": ["子问题1", "子问题2", ...]}

示例：
用户：什么是RAG？它和传统搜索有什么区别？
输出：{"rewrite": "RAG检索增强生成的定义及其与传统搜索的区别", "sub_questions": ["什么是RAG？", "RAG和传统搜索有什么区别？"]}"""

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
        """改写问题并拆分为子问题

        对应 Java 的 MultiQuestionRewriteService.rewriteWithSplit()
        """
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
        """调用 LLM 进行改写 + 拆分

        对应 Java 的 callLLMRewriteAndSplit()
        """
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
        """解析 LLM 的 JSON 响应

        对应 Java 的 parseRewriteAndSplit()
        """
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
        """回退方案：基于标点符号拆分

        对应 Java 的 ruleBasedSplit()
        """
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
        """基本规范化（对应 Java 的 QueryTermMappingService.normalize）"""
        return question.strip()

    @staticmethod
    def _strip_markdown_fence(text: str) -> str:
        """去除 ```json ... ``` 代码块标记"""
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()
