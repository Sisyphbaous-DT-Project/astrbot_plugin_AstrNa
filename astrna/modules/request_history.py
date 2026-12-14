"""让请求期占位符只影响模型输入，不触发事件日志重写。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from ..utils.host_compat import load_attr, load_class
from ..utils.patching import (
    is_wrapper_active,
    mark_wrapper_active,
    mark_wrapper_inactive,
    same_callable,
    unwrap_inactive_wrapper,
)


class RequestHistory:
    """图片和工具模块共用一个历史比较入口。"""

    _sanitizers: dict[type, Callable] = {}
    _writer_cls: type | None = None
    _wrapper: Any = None

    @classmethod
    def install(cls, owner: type, sanitize: Callable) -> None:
        writer_cls = load_class("astrbot.core.agent.conversation_events", "ConversationEventWriter")
        original = getattr(writer_cls, "stage_history", None)
        if not callable(original):
            return
        cls._sanitizers[owner] = sanitize
        if cls._writer_cls is writer_cls:
            return

        def stage_history(writer: Any, history: list[dict], **kwargs: Any) -> Any:
            if is_wrapper_active(stage_history) and kwargs.get("reason", "legacy_replace") == "legacy_replace":
                history = cls._for_storage(writer, history, kwargs.get("origin"))
            return original(writer, history, **kwargs)

        mark_wrapper_active(stage_history, original)
        cls._wrapper = stage_history
        cls._writer_cls = writer_cls
        writer_cls.stage_history = stage_history

    @classmethod
    def uninstall(cls, owner: type) -> None:
        cls._sanitizers.pop(owner, None)
        if cls._sanitizers or cls._writer_cls is None:
            return
        wrapper = cls._wrapper
        mark_wrapper_inactive(wrapper)
        if same_callable(cls._writer_cls.stage_history, wrapper):
            cls._writer_cls.stage_history = unwrap_inactive_wrapper(wrapper)
        cls._writer_cls = None
        cls._wrapper = None

    @classmethod
    def _for_storage(cls, writer: Any, history: list[dict], origin: str | None) -> list[dict]:
        if origin in ("system", "user"):
            return history

        base_messages = getattr(writer, "_astrna_history_base", None)
        remember_base = base_messages is None
        if remember_base:
            entries = getattr(writer, "_entries", None)
            if not entries:
                return history
            base_messages = [deepcopy(entry["message"]) for entry in entries]

        if len(history) < len(base_messages):
            return history

        projected = base_messages
        for sanitize in cls._sanitizers.values():
            projected, _ = sanitize(projected)

        persistent_messages = load_attr(
            "astrbot.core.db.conversation", "persistent_messages"
        )
        if callable(persistent_messages):
            normalized = []
            for message in history[: len(base_messages)]:
                normalized.extend(persistent_messages([message]))
            if normalized != projected:
                return history
        elif history[: len(base_messages)] != projected:
            return history

        if remember_base:
            writer._astrna_history_base = base_messages

        # 只还原请求开始时的旧历史前缀，本轮新增消息仍由宿主按原顺序暂存。
        return base_messages + history[len(base_messages) :]
