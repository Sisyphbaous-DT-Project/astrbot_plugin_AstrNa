from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..utils.event_stop import (
    StopAwareScopeToken,
    StopAwareTaskScope,
    event_requests_stop,
)
from ..utils.host_compat import is_internal_result_context
from ..utils.patching import (
    is_wrapper_active,
    mark_wrapper_active,
    mark_wrapper_inactive,
    same_callable,
    unwrap_inactive_wrapper,
)


IMAGE_HISTORY_PLACEHOLDER = "[历史图片：已省略原始图像，仅保留占位符]"
IMAGE_HISTORY_CAPTION_SAVE_WAIT = 60.0
IMAGE_HISTORY_CAPTION_TASK_TIMEOUT = 90.0
_CAPTION_POLL_INTERVAL = 0.05
_CAPTION_MAX_BYTES = 2400


def _monotonic() -> float:
    return asyncio.get_running_loop().time()
DEFAULT_IMAGE_HISTORY_CAPTION_PROMPT = "Please describe the image using Chinese."


@dataclass
class _ImageHistoryCaptionPending:
    task: asyncio.Task[str] | None
    sources: tuple[str, ...]
    event: Any
    scope_token: StopAwareScopeToken
    generation: object
    started_at: float
    total_deadline: float
    finish_by: float
    target_message: Any = None
    completed_at: float | None = None
    result: str = ""
    deadline_changed: asyncio.Event = field(default_factory=asyncio.Event)


class ImageHistoryContextModule:
    """清理历史 base64 图片，并可并发准备持久的图片转述摘要。"""

    _agent_history_module: Any = None
    _agent_history_original: Any = None
    _agent_history_wrapper: Any = None
    _agent_session_module: Any = None
    _agent_session_original: Any = None
    _internal_stage_cls: type | None = None
    _original_save_to_history: Any = None
    _save_history_wrapper: Any = None
    _active_module: ImageHistoryContextModule | None = None

    def __init__(self, logger: Any):
        self.logger = logger
        self._installed = False
        self._missing_stage_warned = False
        self._missing_method_warned = False
        self._missing_session_warned = False
        self._caption_enabled = False
        self._caption_generation = object()
        self._caption_scope = StopAwareTaskScope()
        self._caption_tasks: set[asyncio.Task[str]] = set()

    def install(self) -> bool:
        module_cls = type(self)
        if self._installed and module_cls._active_module is self:
            return True

        installed = self._install_agent_history()
        if not installed:
            installed = self._install_legacy_history()
        if not installed:
            if not self._missing_stage_warned:
                self._log("warning", "AstrNa 未找到历史保存入口，跳过优化图片历史上下文。")
                self._missing_stage_warned = True
            return False

        module_cls._active_module = self
        self._installed = True
        return True

    def _install_agent_history(self) -> bool:
        """优先包装新版唯一的原生历史提交入口。"""

        module_cls = type(self)
        history_module = load_agent_history_module()
        original = getattr(history_module, "save_agent_history", None)
        if not callable(original):
            return False

        if (
            module_cls._agent_history_module is not None
            and module_cls._agent_history_module is not history_module
        ):
            module_cls.restore_patch()

        if module_cls._agent_history_original is None:
            module_cls._agent_history_module = history_module
            module_cls._agent_history_original = original
            original_save_agent_history = original

            async def astrna_save_agent_history(*args: Any, **kwargs: Any) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_save_agent_history):
                    active_module = None
                if active_module is not None:
                    try:
                        updated = await active_module.optimize_save_history_call_async(
                            original_save_agent_history,
                            args,
                            kwargs,
                        )
                        if module_cls._active_module is active_module:
                            args, kwargs = updated
                    except Exception as exc:  # noqa: BLE001
                        active_module._log(
                            "warning",
                            "AstrNa 清理保存图片历史上下文失败: %s",
                            exc,
                        )
                return await original_save_agent_history(*args, **kwargs)

            astrna_save_agent_history._astrna_image_history_context_patch = True
            mark_wrapper_active(astrna_save_agent_history, original_save_agent_history)
            module_cls._agent_history_wrapper = astrna_save_agent_history
            history_module.save_agent_history = astrna_save_agent_history
            self._bind_session_mirror(
                astrna_save_agent_history,
                original_save_agent_history,
            )

        return True

    def _bind_session_mirror(self, wrapper: Any, previous: Any) -> None:
        """同步会话模块顶部 from-import 拿到的那份同名引用。"""

        module_cls = type(self)
        session_module = load_agent_session_module()
        bound = getattr(session_module, "save_agent_history", None)
        if session_module is not None and same_callable(bound, previous):
            module_cls._agent_session_module = session_module
            module_cls._agent_session_original = bound
            session_module.save_agent_history = wrapper
            return

        if not self._missing_session_warned:
            self._log(
                "debug",
                "AstrNa 未同步会话模块的历史保存引用，保存阶段清理可能不生效。",
            )
            self._missing_session_warned = True

    def _install_legacy_history(self) -> bool:
        """旧版宿主仍以 InternalAgentSubStage._save_to_history 提交历史。"""

        module_cls = type(self)
        internal_stage_cls = load_internal_stage_cls()
        if internal_stage_cls is None:
            return False

        original = getattr(internal_stage_cls, "_save_to_history", None)
        if not callable(original):
            if not self._missing_method_warned:
                self._log("warning", "AstrNa 未找到 _save_to_history，跳过优化图片历史上下文。")
                self._missing_method_warned = True
            return False

        if (
            module_cls._internal_stage_cls is not None
            and module_cls._internal_stage_cls is not internal_stage_cls
        ):
            module_cls.restore_patch()

        if module_cls._original_save_to_history is None:
            module_cls._internal_stage_cls = internal_stage_cls
            module_cls._original_save_to_history = original
            original_save_to_history = original

            async def astrna_save_to_history(*args: Any, **kwargs: Any) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_save_to_history):
                    active_module = None
                if active_module is not None:
                    try:
                        updated = await active_module.optimize_save_history_call_async(
                            original_save_to_history,
                            args,
                            kwargs,
                        )
                        event = kwargs.get("event", args[1] if len(args) > 1 else None)
                        stopped = getattr(event, "is_stopped", None)
                        if callable(stopped) and stopped():
                            return None
                        if module_cls._active_module is active_module:
                            args, kwargs = updated
                    except Exception as exc:  # noqa: BLE001
                        active_module._log(
                            "warning",
                            "AstrNa 清理保存图片历史上下文失败: %s",
                            exc,
                        )
                return await original_save_to_history(*args, **kwargs)

            astrna_save_to_history._astrna_image_history_context_patch = True
            mark_wrapper_active(astrna_save_to_history, original_save_to_history)
            module_cls._save_history_wrapper = astrna_save_to_history
            internal_stage_cls._save_to_history = astrna_save_to_history

        return True

    def terminate(self, *, preserve_state: bool = False) -> None:
        if not preserve_state:
            self.configure_caption(False)
        module_cls = type(self)
        if self._installed and module_cls._active_module is self:
            module_cls.restore_patch()
        self._installed = False

    @classmethod
    def restore_patch(cls) -> None:
        cls._restore_agent_history()
        mark_wrapper_inactive(cls._save_history_wrapper)
        if cls._internal_stage_cls is not None and cls._original_save_to_history is not None:
            current = getattr(cls._internal_stage_cls, "_save_to_history", None)
            if same_callable(current, cls._save_history_wrapper):
                cls._internal_stage_cls._save_to_history = unwrap_inactive_wrapper(
                    cls._original_save_to_history,
                )
        cls._internal_stage_cls = None
        cls._original_save_to_history = None
        cls._save_history_wrapper = None
        cls._active_module = None

    @classmethod
    def _restore_agent_history(cls) -> None:
        wrapper = cls._agent_history_wrapper
        if wrapper is None:
            return
        mark_wrapper_inactive(wrapper)
        for module, previous in (
            (cls._agent_history_module, cls._agent_history_original),
            (cls._agent_session_module, cls._agent_session_original),
        ):
            if module is None or previous is None:
                continue
            current = getattr(module, "save_agent_history", None)
            if same_callable(current, wrapper):
                module.save_agent_history = unwrap_inactive_wrapper(previous)
        cls._agent_history_module = None
        cls._agent_history_original = None
        cls._agent_history_wrapper = None
        cls._agent_session_module = None
        cls._agent_session_original = None

    def configure_caption(self, enabled: bool) -> None:
        """同步子开关；真实关闭时取消全部在途转述，链重排不调用这里。"""
        enabled = bool(enabled)
        if self._caption_enabled == enabled:
            return
        self._caption_enabled = enabled
        if enabled:
            return
        self._caption_generation = object()
        self._caption_scope.cancel_pending()
        for task in tuple(self._caption_tasks):
            if not task.done():
                task.cancel()

    def start_caption(
        self,
        *,
        context: Any,
        event: Any,
        req: Any,
        config: Mapping[str, Any],
        image_caption: Any = None,
    ) -> bool:
        """冻结本轮图片与配置，在后台并发准备历史摘要。"""
        if (
            not self._caption_enabled
            or not config.get("optimize_image_history_context", False)
            or not config.get("image_history_caption_enabled", False)
            or getattr(req, "_astrna_image_history_caption_pending", None) is not None
            or is_internal_result_context(event=event)
        ):
            return False
        provider_id = config.get("image_history_caption_provider_id", "")
        if not isinstance(provider_id, str) or not provider_id.strip():
            return False
        images = collect_caption_images(req)
        if not images:
            return False

        image_urls = [url for url, _ in images]
        sources = tuple(source for _, source in images)
        caption_config = read_caption_config(context, event)
        scope_token = self._caption_scope.capture_token()
        started_at = _monotonic()
        total_deadline = started_at + IMAGE_HISTORY_CAPTION_TASK_TIMEOUT
        pending = _ImageHistoryCaptionPending(
            task=None,
            sources=sources,
            event=event,
            scope_token=scope_token,
            generation=self._caption_generation,
            started_at=started_at,
            total_deadline=total_deadline,
            finish_by=total_deadline,
        )
        pending.task = asyncio.create_task(
            self._run_caption_task(
                pending,
                context=context,
                event=event,
                req=req,
                provider_id=provider_id.strip(),
                image_urls=image_urls,
                caption_config=caption_config,
                image_caption=image_caption,
            )
        )
        setattr(req, "_astrna_image_history_caption_pending", pending)
        self._caption_tasks.add(pending.task)
        pending.task.add_done_callback(self._on_caption_task_done)
        return True

    async def _run_caption_task(
        self,
        pending: _ImageHistoryCaptionPending,
        *,
        context: Any,
        event: Any,
        req: Any,
        provider_id: str,
        image_urls: list[str],
        caption_config: dict[str, Any],
        image_caption: Any,
    ) -> str:
        async def request() -> str:
            result = await self._request_caption(
                context=context,
                event=event,
                req=req,
                provider_id=provider_id,
                image_urls=image_urls,
                caption_config=caption_config,
                image_caption=image_caption,
            )
            pending.result = result
            pending.completed_at = _monotonic()
            pending.deadline_changed.set()
            return result

        operation = asyncio.ensure_future(
            self._caption_scope.run(event, request, token=pending.scope_token)
        )
        try:
            return await self._wait_caption_operation(pending, operation)
        except asyncio.CancelledError:
            operation.cancel()
            raise
        except Exception as exc:  # noqa: BLE001
            self._log("warning", "AstrNa 后台图片转述失败，回退原占位符: %s", exc)
            return ""

    async def _wait_caption_operation(
        self, pending: _ImageHistoryCaptionPending, operation: asyncio.Future[Any],
    ) -> str:
        try:
            while not (
                event_requests_stop(pending.event)
                or pending.generation is not self._caption_generation
            ):
                if pending.completed_at is not None:
                    return pending.result if pending.completed_at < pending.finish_by else ""
                if operation.done():
                    operation.result()
                    return ""
                remaining = pending.finish_by - _monotonic()
                if remaining <= 0:
                    return ""
                pending.deadline_changed.clear()
                changed = asyncio.create_task(pending.deadline_changed.wait())
                try:
                    await asyncio.wait(
                        (operation, changed),
                        timeout=min(_CAPTION_POLL_INTERVAL, remaining),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    changed.cancel()
                    await asyncio.gather(changed, return_exceptions=True)
            return ""
        finally:
            if not operation.done():
                operation.cancel()

    def _shorten_caption_for_save(self, pending: _ImageHistoryCaptionPending) -> None:
        pending.finish_by = min(
            pending.finish_by,
            pending.total_deadline,
            _monotonic() + IMAGE_HISTORY_CAPTION_SAVE_WAIT,
        )
        pending.deadline_changed.set()

    async def _request_caption(
        self,
        *,
        context: Any,
        event: Any,
        req: Any,
        provider_id: str,
        image_urls: list[str],
        caption_config: dict[str, Any],
        image_caption: Any,
    ) -> str:
        getter = getattr(context, "get_provider_by_id", None)
        provider = getter(provider_id) if callable(getter) else None
        text_chat = getattr(provider, "text_chat", None)
        if not callable(text_chat):
            raise RuntimeError("未找到可用的图片转述模型")
        if image_caption is not None:
            caption_config = await image_caption.build_image_caption_config(
                event,
                req,
                caption_config,
            )
        response = await text_chat(
            prompt=caption_config["image_caption_prompt"],
            image_urls=image_urls,
        )
        return str(getattr(response, "completion_text", "") or "").strip()

    def _on_caption_task_done(self, task: asyncio.Task[str]) -> None:
        self._caption_tasks.discard(task)
        try:
            task.exception()
        except BaseException:
            pass

    def sanitize_request(self, req: Any) -> None:
        if req is None:
            return

        contexts = parse_history_value(getattr(req, "contexts", None))
        if contexts is not None:
            sanitized, changed = sanitize_contexts(contexts)
            if changed:
                try:
                    req.contexts = sanitized
                except Exception:  # noqa: BLE001
                    pass

        conversation = getattr(req, "conversation", None)
        raw_history = getattr(conversation, "history", None)
        history_contexts = parse_history_value(raw_history)
        if history_contexts is not None:
            sanitized_history, changed = sanitize_contexts(history_contexts)
            if changed:
                try:
                    conversation.history = serialize_history_like(
                        raw_history,
                        sanitized_history,
                    )
                except Exception:  # noqa: BLE001
                    pass

    async def optimize_save_history_call_async(
        self,
        original_method: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        req = parse_save_history_request(original_method, args, kwargs)
        parsed = parse_save_history_call(original_method, args, kwargs)
        messages = parsed[0] if parsed is not None else None
        target = find_caption_user_index(messages, req) if isinstance(messages, list) else None
        try:
            bound = inspect.signature(original_method).bind_partial(*args, **kwargs)
            arguments = {**bound.arguments, **kwargs}
        except (TypeError, ValueError):
            arguments = kwargs
        event = arguments.get("event", args[1] if len(args) > 1 else None)
        response = arguments.get("llm_response", args[3] if len(args) > 3 else None)
        writer = arguments.get("writer")
        checkpoint = getattr(event, "get_extra", lambda *_: None)("llm_checkpoint_id")
        tools = getattr(req, "tool_calls_result", None)
        can_save = not getattr(writer, "closed", False) and (
            arguments.get("user_aborted", False)
            or (getattr(response, "role", None) == "assistant" and (
                bool(getattr(response, "completion_text", None)) or bool(tools)
            ))
            or (getattr(response, "role", None) != "assistant" and (
                bool(getattr(writer, "turn_id", None)) or bool(checkpoint)
                or (response is None and bool(tools))
            ))
        )
        summary = await self._wait_for_caption_summary(req, eligible=target is not None and can_save)
        return self.optimize_save_history_call(
            original_method,
            args,
            kwargs,
            caption_summary=summary,
        )

    async def _wait_for_caption_summary(self, req: Any, *, eligible: bool = True) -> str:
        pending = getattr(req, "_astrna_image_history_caption_pending", None)
        if (
            pending is None
            or pending.task is None
            or not self._caption_enabled
            or pending.generation is not self._caption_generation
        ):
            return ""
        if not eligible or getattr(req, "conversation", None) is None:
            pending.finish_by = min(pending.finish_by, _monotonic())
            pending.deadline_changed.set()
            return ""
        self._shorten_caption_for_save(pending)
        try:
            result = await asyncio.shield(pending.task)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                pending.task.cancel()
                raise
            return ""
        if (
            event_requests_stop(pending.event)
            or pending.generation is not self._caption_generation
            or pending.completed_at is None
            or pending.completed_at >= pending.finish_by
        ):
            return ""
        caption = result.strip()
        if not caption:
            return ""
        sources = "、".join(
            f"图 {index}（{source}）"
            for index, source in enumerate(pending.sources, start=1)
        )
        summary = f"[本轮图片转述]\n{sources}\n{caption}"
        encoded = summary.encode("utf-8")
        if len(encoded) > _CAPTION_MAX_BYTES:
            return encoded[:_CAPTION_MAX_BYTES - 3].decode("utf-8", errors="ignore") + "…"
        return summary

    def optimize_save_history_call(
        self,
        original_method: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        caption_summary: str = "",
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """仅在成功转述时向准确的本轮 user 追加摘要，旧版保留图片占位。

        新版纯图片精简已经在模型出站副本完成；这里不为此改写整段历史。
        """

        parsed = parse_save_history_call(original_method, args, kwargs)
        if parsed is None:
            return args, kwargs

        all_messages, setter = parsed
        if not isinstance(all_messages, list):
            return args, kwargs

        target_index = None
        if caption_summary:
            target_index = find_caption_user_index(
                all_messages,
                parse_save_history_request(original_method, args, kwargs),
            )
        if kwargs.get("writer") is not None:
            sanitized_messages, changed = all_messages, False
        else:
            sanitized_messages, changed = sanitize_messages(all_messages)
        if target_index is not None:
            sanitized_messages, caption_changed = append_caption_summary(
                sanitized_messages,
                target_index,
                caption_summary,
            )
            changed = changed or caption_changed
        if not changed:
            return args, kwargs

        return setter(sanitized_messages)

    def _log(self, level: str, *args: Any) -> None:
        log = getattr(self.logger, level, None)
        if callable(log):
            log(*args)


def read_caption_config(context: Any, event: Any) -> dict[str, Any]:
    """读取当前 UMO 的有效转述提示词，缺失时回退全局配置。"""
    get_config = getattr(context, "get_config", None)
    effective_config = None
    if callable(get_config):
        try:
            effective_config = get_config(
                umo=getattr(event, "unified_msg_origin", None),
            )
        except Exception:  # noqa: BLE001
            effective_config = None
    def provider_settings(config: Any) -> Mapping[str, Any]:
        if isinstance(config, Mapping) and isinstance(
            config.get("provider_settings"),
            Mapping,
        ):
            return config["provider_settings"]
        return {}

    effective_settings = provider_settings(effective_config)
    global_config = None
    if callable(get_config) and not effective_settings.get("image_caption_prompt"):
        try:
            global_config = get_config()
        except Exception:  # noqa: BLE001
            global_config = None
    global_settings = provider_settings(global_config)
    prompt = DEFAULT_IMAGE_HISTORY_CAPTION_PROMPT
    for candidate in (
        effective_settings.get("image_caption_prompt"),
        global_settings.get("image_caption_prompt"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            prompt = candidate
            break
    caption_config = dict(effective_settings or global_settings)
    caption_config["image_caption_prompt"] = prompt
    return caption_config


def collect_caption_images(req: Any) -> list[tuple[str, str]]:
    """按宿主组装顺序收集持久图片，临时图片不生成持久摘要。"""
    from .quoted_bot_media import find_quoted_image_url_indices

    images: list[tuple[str, str]] = []
    quoted_indices = set(find_quoted_image_url_indices(req))
    for part in getattr(req, "extra_user_content_parts", None) or []:
        if isinstance(part, dict):
            part_type = part.get("type")
            image_url = part.get("image_url")
            temporary = bool(part.get("_no_save"))
        else:
            part_type = getattr(part, "type", None)
            image_url = getattr(part, "image_url", None)
            temporary = bool(getattr(part, "_no_save", False))
        url = extract_image_url(image_url)
        if part_type == "image_url" and url and not temporary:
            images.append((url, "引用图"))
    for index, url in enumerate(getattr(req, "image_urls", None) or []):
        if isinstance(url, str) and url:
            images.append((url, "引用图" if index in quoted_indices else "图片"))
    return images


def find_caption_user_index(messages: list[Any], req: Any) -> int | None:
    """仅定位宿主组装时已经绑定的本轮用户对象。"""
    pending = getattr(req, "_astrna_image_history_caption_pending", None)
    target = getattr(pending, "target_message", None)
    if target is None or getattr(target, "_no_save", False):
        return None
    return next((index for index, message in enumerate(messages) if message is target), None)


def append_caption_summary(
    messages: list[Any],
    index: int,
    summary: str,
) -> tuple[list[Any], bool]:
    """在已确认的初始用户消息下标追加摘要。"""
    message = messages[index]
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    if isinstance(content, str):
        template = {"type": "text"} if isinstance(message, dict) else content
        content = [create_text_part_like(template, content)]
    if not isinstance(content, list):
        return messages, False
    template = next(
        (
            part
            for part in content
            if not (
                bool(part.get("_no_save"))
                if isinstance(part, dict)
                else bool(getattr(part, "_no_save", False))
            )
        ),
        None,
    )
    if template is None:
        return messages, False
    updated_content = [*content, create_text_part_like(template, summary)]
    if isinstance(message, dict):
        updated_message = dict(message)
        updated_message["content"] = updated_content
    else:
        updated_message = clone_message(message, content=updated_content)
    updated_messages = list(messages)
    updated_messages[index] = updated_message
    return updated_messages, True


def sanitize_contexts(contexts: list[Any]) -> tuple[list[Any], bool]:
    return sanitize_messages(contexts)


def sanitize_messages(messages: list[Any]) -> tuple[list[Any], bool]:
    changed = False
    sanitized_messages = list(messages)
    for index, message in enumerate(sanitized_messages):
        sanitized_message, message_changed = sanitize_message(message)
        if message_changed:
            sanitized_messages[index] = sanitized_message
            changed = True
    return (sanitized_messages if changed else messages), changed


def sanitize_message(message: Any) -> tuple[Any, bool]:
    if isinstance(message, dict):
        content = message.get("content")
        sanitized_content, changed = sanitize_content(content)
        if not changed:
            return message, False
        sanitized = dict(message)
        sanitized["content"] = sanitized_content
        return sanitized, True

    content = getattr(message, "content", None)
    sanitized_content, changed = sanitize_content(content)
    if not changed:
        return message, False
    return clone_message(message, content=sanitized_content), True


def sanitize_content(content: Any) -> tuple[Any, bool]:
    if not isinstance(content, list):
        return content, False

    changed = False
    sanitized_parts = list(content)
    for index, part in enumerate(sanitized_parts):
        sanitized_part, part_changed = sanitize_part(part)
        if part_changed:
            sanitized_parts[index] = sanitized_part
            changed = True
    return (sanitized_parts if changed else content), changed


def sanitize_part(part: Any) -> tuple[Any, bool]:
    if not is_base64_image_part(part):
        return part, False
    return create_text_part_like(part, IMAGE_HISTORY_PLACEHOLDER), True


def is_base64_image_part(part: Any) -> bool:
    part_type = ""
    image_url: Any = None
    if isinstance(part, dict):
        part_type = str(part.get("type", ""))
        image_url = part.get("image_url")
    else:
        part_type = str(getattr(part, "type", ""))
        image_url = getattr(part, "image_url", None)

    if part_type != "image_url":
        return False

    url = extract_image_url(image_url)
    if not isinstance(url, str):
        return False
    normalized_url = url.lstrip().lower()
    metadata = normalized_url.split(",", 1)[0]
    return metadata.startswith("data:image/") and ";base64" in metadata


def extract_image_url(image_url: Any) -> str | None:
    if isinstance(image_url, dict):
        url = image_url.get("url")
        return url if isinstance(url, str) else None
    url = getattr(image_url, "url", None)
    return url if isinstance(url, str) else None


def create_text_part_like(original_part: Any, text: str) -> Any:
    if isinstance(original_part, dict):
        replacement = {"type": "text", "text": text}
        if original_part.get("_no_save"):
            replacement["_no_save"] = True
        return replacement

    try:
        from astrbot.core.agent.message import TextPart
    except Exception:
        TextPart = None  # type: ignore[assignment]

    if TextPart is not None:
        try:
            return inherit_no_save(original_part, TextPart(text=text))
        except Exception:  # noqa: BLE001
            pass

    part = type("AstrNaImageHistoryTextPart", (), {})()
    part.type = "text"
    part.text = text
    return inherit_no_save(original_part, part)


def inherit_no_save(original_part: Any, replacement_part: Any) -> Any:
    if not bool(getattr(original_part, "_no_save", False)):
        return replacement_part
    marker = getattr(replacement_part, "mark_as_temp", None)
    if callable(marker):
        try:
            marked = marker()
            if marked is not None:
                replacement_part = marked
        except Exception:  # noqa: BLE001
            pass
    try:
        setattr(replacement_part, "_no_save", True)
    except Exception:  # noqa: BLE001
        pass
    return replacement_part


def clone_message(message: Any, *, content: Any) -> Any:
    try:
        return replace(message, content=content)
    except Exception:  # noqa: BLE001
        pass
    if hasattr(message, "model_copy"):
        try:
            return message.model_copy(update={"content": content}, deep=True)
        except TypeError:
            try:
                return message.model_copy(update={"content": content})
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass
    try:
        copied = message.__class__.__new__(message.__class__)
        copied.__dict__.update(getattr(message, "__dict__", {}))
        setattr(copied, "content", content)
        return copied
    except Exception:  # noqa: BLE001
        raise TypeError("无法复制 AstrBot 历史消息") from None


def parse_history_value(value: Any) -> list[Any] | None:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(parsed, list):
            return parsed
    return None


def serialize_history_like(original: Any, contexts: list[Any]) -> Any:
    if isinstance(original, str):
        return json.dumps(contexts, ensure_ascii=False)
    return contexts


def parse_save_history_request(
    original_method: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any | None:
    if "req" in kwargs:
        return kwargs["req"]
    try:
        signature = inspect.signature(original_method)
        bound = signature.bind_partial(*args, **kwargs)
    except Exception:  # noqa: BLE001
        bound = None
    if bound is not None and "req" in bound.arguments:
        return bound.arguments["req"]
    if len(args) > 2:
        return args[2]
    return None


def parse_save_history_call(
    original_method: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any] | None:
    if "all_messages" in kwargs:
        def set_kwarg(value: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
            updated_kwargs = dict(kwargs)
            updated_kwargs["all_messages"] = value
            return args, updated_kwargs

        return kwargs["all_messages"], set_kwarg

    if len(args) > 4:
        def set_positional(value: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
            updated_args = list(args)
            updated_args[4] = value
            return tuple(updated_args), kwargs

        return args[4], set_positional

    try:
        signature = inspect.signature(original_method)
        bound = signature.bind_partial(*args, **kwargs)
    except Exception:  # noqa: BLE001
        return None

    if "all_messages" not in bound.arguments:
        return None

    def set_bound(value: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
        bound.arguments["all_messages"] = value
        return rebuild_call_from_bound(signature, bound, args, kwargs)

    return bound.arguments["all_messages"], set_bound


def rebuild_call_from_bound(
    signature: inspect.Signature,
    bound: inspect.BoundArguments,
    original_args: tuple[Any, ...],
    original_kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    param_names = list(signature.parameters)
    args = list(original_args)
    kwargs = dict(original_kwargs)

    for name, value in bound.arguments.items():
        if name in kwargs:
            kwargs[name] = value
            continue
        try:
            index = param_names.index(name)
        except ValueError:
            continue
        if index < len(args):
            args[index] = value
        else:
            kwargs[name] = value

    return tuple(args), kwargs


def load_internal_stage_cls() -> type | None:
    try:
        from astrbot.core.pipeline.process_stage.method.agent_sub_stages.internal import (
            InternalAgentSubStage,
        )

        return InternalAgentSubStage
    except Exception:  # noqa: BLE001
        return None


def load_agent_history_module() -> Any | None:
    """导入新版历史提交模块，旧宿主没有该模块时返回 None。"""

    try:
        from astrbot.core.astr_agent_runtime import history
    except Exception:  # noqa: BLE001
        return None
    return history


def load_agent_session_module() -> Any | None:
    """导入新版会话模块，用于同步它顶部 from-import 的同名引用。"""

    try:
        from astrbot.core.astr_agent_runtime import session
    except Exception:  # noqa: BLE001
        return None
    return session
