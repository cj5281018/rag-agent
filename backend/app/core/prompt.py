"""Prompt 模板系统 —— 对应 Java 的 PromptTemplateLoader + RAGPromptService + ContextFormatter

- 从 templates/ 目录加载 Jinja2 模板
- 基于片段渲染（对应 Java 的 StringTemplate 分段）
- 基于场景的消息构建（仅知识库、仅系统）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment, FileSystemLoader, TemplateNotFound

from app.models.schemas import ChatMessage, RetrievedChunk

logger = logging.getLogger(__name__)


class PromptTemplateLoader:
    """Prompt 模板加载器 —— 对应 Java 的 PromptTemplateLoader

    使用 Jinja2 替代 Java 的 StringTemplate 库。
    模板存储在 templates/ 目录中。
    """

    def __init__(self, templates_dir: str = "templates"):
        """初始化模板加载器"""
        self._env = Environment(
            loader=FileSystemLoader(templates_dir),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def load(self, template_name: str) -> str:
        """加载模板的源文本（对应 Java 的 load(templateName)）"""
        try:
            template = self._env.get_template(template_name)
            return template.render()
        except TemplateNotFound:
            logger.warning("模板未找到: %s", template_name)
            return ""

    def render(self, template_name: str, variables: dict[str, Any] | None = None) -> str:
        """用变量渲染模板（对应 Java 的 render(templateName, variables)）"""
        try:
            template = self._env.get_template(template_name)
            return template.render(**(variables or {}))
        except TemplateNotFound:
            logger.warning("模板未找到: %s", template_name)
            return ""
        except Exception as e:
            logger.warning("渲染模板 %s 失败: %s", template_name, e)
            return ""


class RAGPromptService:
    """RAG Prompt 服务 —— 对应 Java 的 RAGPromptService

    构建 LLM 聊天的完整消息列表，选择合适的系统提示词
    并格式化检索上下文。
    """

    def __init__(self, template_loader: PromptTemplateLoader):
        """初始化 Prompt 服务"""
        self._templates = template_loader

    def build_kb_messages(
        self,
        question: str,
        kb_context: str,
        history: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        """构建知识库增强回答的消息

        对应 Java 的 RAGPromptService.buildStructuredMessages()（知识库场景）

        参数:
            question: 用户改写后的问题
            kb_context: 格式化后的检索上下文字符串
            history: 对话历史

        返回:
            用于 LLM API 调用的 ChatMessage 列表
        """
        messages: list[ChatMessage] = []

        # 带有上下文的系统提示
        if kb_context:
            system = self._templates.render("answer_chat_kb.j2", {
                "kb_context": kb_context,
            })
        else:
            system = self._templates.load("answer_chat_system.j2")
        messages.append(ChatMessage.system(system))

        # 对话历史
        if history:
            messages.extend(history)

        # 用户问题
        messages.append(ChatMessage.user(question))

        return messages

    def build_system_messages(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        """构建纯系统聊天的消息（无检索）

        对应 Java 的 handleSystemOnly() 路径
        """
        messages: list[ChatMessage] = []

        system = self._templates.load("answer_chat_system.j2")
        messages.append(ChatMessage.system(system))

        if history:
            messages.extend(history)

        messages.append(ChatMessage.user(question))

        return messages
