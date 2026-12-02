from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from ..utils.event_stop import (
    STOP_AWARE_COMPLETED,
    STOP_AWARE_EVENT_STOPPED,
    StopAwareResult,
    StopAwareScopeToken,
    StopAwareTaskScope,
    event_requests_stop,
)
from ..utils.patching import (
    is_wrapper_active,
    mark_wrapper_active,
    mark_wrapper_inactive,
    same_callable,
    unwrap_inactive_wrapper,
)
from .group_chat_context_handoff import GroupChatContextHandoffModule, select_initial_records


GROUP_CONTEXT_COMPRESS_TIMEOUT_SECONDS = 300
GROUP_CONTEXT_PERSISTENCE_KEY = "group_chat_context_optimizer_state_v1"
GROUP_CONTEXT_PERSISTENCE_VERSION = 1
GROUP_CONTEXT_MAX_PERSISTED_SESSIONS = 128
GROUP_CONTEXT_FALLBACK_RECENT_RECORDS = 20
GROUP_CONTEXT_HEADER_MARKER = "--- BEGIN CONTEXT---"
GROUP_CONTEXT_FOOTER_MARKER = "--- END CONTEXT ---"
GROUP_CONTEXT_BLOCK_HEADER = (
    "<system_reminder>"
    "You are in a group chat. "
    "Belows are recent rolling group chat context:\n"
    f"{GROUP_CONTEXT_HEADER_MARKER}\n"
)
GROUP_CONTEXT_BLOCK_FOOTER = f"\n{GROUP_CONTEXT_FOOTER_MARKER}\n</system_reminder>"
ASTRNA_GROUP_CONTEXT_TITLE = "AstrNa 群聊上下文筛选"
ASTRNA_GROUP_CONTEXT_FALLBACK_TITLE = "AstrNa 最近群聊兜底上下文"
OUTPUT_REQUIRED_MARKERS = ("相关原文", "简短摘要", "说明")
OUTPUT_DISCLAIMER_MARKERS = (
    "不是回复建议",
    "不是给用户的回复建议",
    "不是回答建议",
)
REPLY_SUGGESTION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?"
    r"(?:建议(?:的)?(?:回复|回答)(?:如下|内容)?|(?:回复|回答)建议|"
    r"建议(?:你|主模型)?(?:回复|回答)|"
    r"(?:可以|不妨|你可以|主模型可以)(?:这样)?(?:回复|回答|说))"
    r"\s*(?:[:：]|(?=\s*(?:\n|$)))",
)


@dataclass(slots=True)
class RollingGroupContextSelection:
    records: list[str]


@dataclass(slots=True)
class CurrentMessageIdentity:
    message: str
    sender_id: str
    sender_name: str
    group_id: str
    group_name: str
    unified_msg_origin: str


@dataclass
class _PersistedStateCoordinator:
    """同一事件循环内跨热重载实例共用的持久化协调状态。"""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state: dict[str, Any] = field(
        default_factory=lambda: build_empty_persisted_state(),
    )
    loaded: bool = False
    read_failed: bool = False


class GroupChatContextOptimizerModule:
    """用最近群聊兜底和小模型筛选降低主模型额外上下文噪声。"""

    _group_chat_context_cls: type | None = None
    _original_on_req_llm: Any = None
    _original_handle_message: Any = None
    _original_remove_session: Any = None
    _original_clear_session: Any = None
    _original_clear_platform: Any = None
    _on_req_llm_wrapper: Any = None
    _handle_message_wrapper: Any = None
    _remove_session_wrapper: Any = None
    _clear_session_wrapper: Any = None
    _clear_platform_wrapper: Any = None
    _callback_bindings: list[tuple[Any, str, Any, Any]] = []
    _active_module: GroupChatContextOptimizerModule | None = None
    _deletion_sequence = 0
    _deletion_tasks: set[asyncio.Task] = set()
    _pending_session_deletions: dict[str, int] = {}
    _pending_platform_deletions: dict[str, int] = {}
    _session_generations: dict[str, int] = {}
    _session_deletion_generations: dict[str, int] = {}
    _platform_deletion_generations: dict[str, int] = {}
    _clean_session_writes: dict[str, int] = {}
    _persisted_coordinators: weakref.WeakKeyDictionary[
        asyncio.AbstractEventLoop,
        _PersistedStateCoordinator,
    ] = weakref.WeakKeyDictionary()

    def __init__(
        self,
        context: Any,
        logger: Any,
        *,
        provider_id: str = "",
        kv_store: Any | None = None,
        request_activity_end_callback: Callable[[Any], None] | None = None,
    ):
        self.context = context
        self.logger = logger
        self.kv_store = kv_store
        self._request_activity_end_callback = request_activity_end_callback
        self._stop_scope = StopAwareTaskScope()
        self.provider_id = normalize_provider_id(provider_id)
        self._installed = False
        self._missing_context_warned = False
        self._missing_method_warned = False
        self._empty_provider_logged = False
        self._local_persisted_state_loaded = kv_store is None
        self._local_persisted_state = build_empty_persisted_state()
        self._local_persisted_state_lock = asyncio.Lock()
        self._local_persisted_state_read_failed = False
        self._native_platform_clears: set[str] = set()
        self._session_persistence_locks: weakref.WeakValueDictionary[
            str,
            asyncio.Lock,
        ] = weakref.WeakValueDictionary()
        self._handoff = GroupChatContextHandoffModule(
            logger=logger,
            persisted_snapshot=self._read_initial_persisted_records,
            snapshot_limit=self.resolve_group_message_max_cnt,
        )

    def _persistence_coordinator(self) -> _PersistedStateCoordinator | None:
        if self.kv_store is None:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        coordinators = type(self)._persisted_coordinators
        coordinator = coordinators.get(loop)
        if coordinator is None:
            coordinator = _PersistedStateCoordinator()
            coordinators[loop] = coordinator
        return coordinator

    @property
    def _persisted_state_lock(self) -> asyncio.Lock:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            return coordinator.lock
        return self._local_persisted_state_lock

    @property
    def _persisted_state(self) -> dict[str, Any]:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            return coordinator.state
        return self._local_persisted_state

    @_persisted_state.setter
    def _persisted_state(self, value: dict[str, Any]) -> None:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            coordinator.state = value
        else:
            self._local_persisted_state = value

    @property
    def _persisted_state_loaded(self) -> bool:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            return coordinator.loaded
        return self._local_persisted_state_loaded

    @_persisted_state_loaded.setter
    def _persisted_state_loaded(self, value: bool) -> None:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            coordinator.loaded = value
        else:
            self._local_persisted_state_loaded = value

    @property
    def _persisted_state_read_failed(self) -> bool:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            return coordinator.read_failed
        return self._local_persisted_state_read_failed

    @_persisted_state_read_failed.setter
    def _persisted_state_read_failed(self, value: bool) -> None:
        coordinator = self._persistence_coordinator()
        if coordinator is not None:
            coordinator.read_failed = value
        else:
            self._local_persisted_state_read_failed = value

    def _read_initial_persisted_records(
        self, group_context: Any, event: Any, umo: str,
    ) -> list[str] | None:
        """仅复制边界时已经加载的 KV 来源；首次加载稍后统一通知协调器。"""
        if not self._persisted_state_loaded:
            return None
        if self._session_is_pending_deleted(umo):
            return []
        sessions = self._persisted_state.get("sessions", {})
        session = sessions.get(umo, {})
        values = sanitize_string_list(get_config_value(session, "records", []))
        ids = sanitize_string_list(get_config_value(session, "record_ids", []))
        values = select_initial_records(values, ids, event)
        return values[-self.resolve_group_message_max_cnt(group_context, event):]

    def configure(self, *, provider_id: str = "") -> None:
        self.provider_id = normalize_provider_id(provider_id)

    def set_request_activity_end_callback(
        self,
        callback: Callable[[Any], None] | None,
    ) -> None:
        self._request_activity_end_callback = callback

    def _release_request_activity_if_stopped(self, event: Any) -> None:
        callback = self._request_activity_end_callback
        if callback is None:
            return
        try:
            callback(event)
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 释放 stop 请求活动计数失败: %s", exc)

    def cancel_pending_operations(self) -> None:
        self._stop_scope.cancel_pending()

    async def drain_pending_operations(self, *, timeout: float | None = None) -> bool:
        self.resume_pending_deletions()
        stopped = await self._stop_scope.drain(timeout=timeout)
        tasks = tuple(type(self)._deletion_tasks)
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        same_loop = [
            task for task in tasks
            if not task.done() and current_loop is not None and task.get_loop() is current_loop
        ]
        if same_loop:
            await asyncio.wait(same_loop, timeout=timeout)
        elif any(not task.done() for task in tasks) and timeout:
            await asyncio.sleep(0)
        return stopped and all(task.done() for task in tasks)

    def capture_lifecycle_token(self) -> StopAwareScopeToken:
        return self._stop_scope.capture_token()

    def is_lifecycle_token_current(self, token: StopAwareScopeToken) -> bool:
        return self._stop_scope.is_token_current(token)

    def install(self) -> bool:
        module_cls = type(self)
        if self._installed and module_cls._active_module is self:
            self._handoff.install()
            return True

        group_chat_context_cls = load_group_chat_context_cls()
        if group_chat_context_cls is None:
            if not self._missing_context_warned:
                self._log(
                    "warning",
                    "AstrNa 未找到 GroupChatContext，跳过群聊上下文优化。",
                )
                self._missing_context_warned = True
            return False

        original_on_req_llm = getattr(group_chat_context_cls, "on_req_llm", None)
        if not callable(original_on_req_llm):
            if not self._missing_method_warned:
                self._log(
                    "warning",
                    "AstrNa 未找到 GroupChatContext.on_req_llm，跳过群聊上下文优化。",
                )
                self._missing_method_warned = True
            return False
        original_handle_message = getattr(group_chat_context_cls, "handle_message", None)
        original_remove_session = getattr(group_chat_context_cls, "remove_session", None)
        original_clear_session = getattr(group_chat_context_cls, "clear_session", None)
        original_clear_platform = getattr(group_chat_context_cls, "clear_platform", None)

        if (
            module_cls._group_chat_context_cls is not None
            and module_cls._group_chat_context_cls is not group_chat_context_cls
        ):
            module_cls.restore_patch()

        if module_cls._original_on_req_llm is None:
            module_cls._group_chat_context_cls = group_chat_context_cls
            module_cls._original_on_req_llm = original_on_req_llm

            async def astrna_group_context_on_req_llm(
                group_context_self: Any,
                event: Any,
                req: Any,
            ) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_group_context_on_req_llm):
                    active_module = None
                if active_module is None:
                    return await original_on_req_llm(group_context_self, event, req)
                lifecycle_token = active_module.capture_lifecycle_token()
                return await active_module.optimize_on_req_llm(
                    group_context_self,
                    event,
                    req,
                    lifecycle_token=lifecycle_token,
                )

            astrna_group_context_on_req_llm._astrna_group_context_optimizer_patch = True
            mark_wrapper_active(astrna_group_context_on_req_llm, original_on_req_llm)
            module_cls._on_req_llm_wrapper = astrna_group_context_on_req_llm
            group_chat_context_cls.on_req_llm = astrna_group_context_on_req_llm

        if callable(original_handle_message) and module_cls._original_handle_message is None:
            module_cls._original_handle_message = original_handle_message

            async def astrna_group_context_handle_message(
                group_context_self: Any,
                event: Any,
            ) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_group_context_handle_message):
                    active_module = None
                if active_module is not None and event_requests_stop(event):
                    return None
                if active_module is not None and not active_module._handoff.event_is_current(event):
                    return None
                lifecycle_token = (
                    active_module.capture_lifecycle_token()
                    if active_module is not None
                    else None
                )
                if (
                    active_module is not None
                    and lifecycle_token is not None
                    and active_module.is_lifecycle_token_current(lifecycle_token)
                ):
                    umo = getattr(event, "unified_msg_origin", "")
                    if umo:
                        active_module.begin_group_session(umo)
                    await active_module.restore_group_context(
                        group_context_self,
                        event,
                        lifecycle_token=lifecycle_token,
                    )
                if event_requests_stop(event):
                    return None
                if active_module is not None and not active_module._handoff.event_is_current(event):
                    return None
                ret = await original_handle_message(group_context_self, event)
                if (
                    active_module is not None
                    and lifecycle_token is not None
                    and active_module.is_lifecycle_token_current(lifecycle_token)
                ):
                    active_module.publish_native_record(group_context_self, event)
                if (
                    active_module is not None
                    and lifecycle_token is not None
                    and active_module.is_lifecycle_token_current(lifecycle_token)
                    and not event_requests_stop(event)
                    and active_module._handoff.event_is_current(event)
                ):
                    await active_module.persist_group_context(
                        group_context_self,
                        event,
                        lifecycle_token=lifecycle_token,
                    )
                return ret

            astrna_group_context_handle_message._astrna_group_context_optimizer_patch = True
            mark_wrapper_active(
                astrna_group_context_handle_message,
                original_handle_message,
            )
            module_cls._handle_message_wrapper = astrna_group_context_handle_message
            group_chat_context_cls.handle_message = astrna_group_context_handle_message

        if callable(original_clear_session) and module_cls._original_clear_session is None:
            module_cls._original_clear_session = original_clear_session

            def astrna_group_context_clear_session(
                group_context_self: Any,
                umo: str,
            ) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_group_context_clear_session):
                    active_module = None
                if active_module is None:
                    return original_clear_session(group_context_self, umo)
                platform_id = umo.partition(":")[0]
                if platform_id in active_module._native_platform_clears:
                    return original_clear_session(group_context_self, umo)
                token = active_module.mark_session_deleted(group_context_self, umo)
                active_module.schedule_session_deletion(umo, token)
                return original_clear_session(group_context_self, umo)

            astrna_group_context_clear_session._astrna_group_context_optimizer_patch = True
            mark_wrapper_active(
                astrna_group_context_clear_session,
                original_clear_session,
            )
            module_cls._clear_session_wrapper = astrna_group_context_clear_session
            group_chat_context_cls.clear_session = astrna_group_context_clear_session

        if callable(original_clear_platform) and module_cls._original_clear_platform is None:
            module_cls._original_clear_platform = original_clear_platform

            def astrna_group_context_clear_platform(
                group_context_self: Any,
                platform_id: str,
            ) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_group_context_clear_platform):
                    active_module = None
                if active_module is None:
                    return original_clear_platform(group_context_self, platform_id)
                token = active_module.mark_platform_deleted(platform_id)
                active_module.schedule_platform_deletion(platform_id, token)
                active_module._native_platform_clears.add(platform_id)
                try:
                    return original_clear_platform(group_context_self, platform_id)
                finally:
                    active_module._native_platform_clears.discard(platform_id)

            astrna_group_context_clear_platform._astrna_group_context_optimizer_patch = True
            mark_wrapper_active(
                astrna_group_context_clear_platform,
                original_clear_platform,
            )
            module_cls._clear_platform_wrapper = astrna_group_context_clear_platform
            group_chat_context_cls.clear_platform = astrna_group_context_clear_platform

        if (
            callable(original_remove_session)
            and not callable(original_clear_session)
            and module_cls._original_remove_session is None
        ):
            module_cls._original_remove_session = original_remove_session

            async def astrna_group_context_remove_session(
                group_context_self: Any,
                event: Any,
            ) -> Any:
                active_module = module_cls._active_module
                if not is_wrapper_active(astrna_group_context_remove_session):
                    active_module = None
                if active_module is None:
                    return await original_remove_session(group_context_self, event)
                umo = getattr(event, "unified_msg_origin", "")
                if not umo:
                    return await original_remove_session(group_context_self, event)
                token = active_module.mark_session_deleted(group_context_self, umo)
                async with active_module.get_session_persistence_lock(umo):
                    ret = await original_remove_session(group_context_self, event)
                    await active_module.delete_persisted_group_context(
                        event,
                        lock_held=True,
                        deletion_token=token,
                    )
                    return ret

            astrna_group_context_remove_session._astrna_group_context_optimizer_patch = True
            mark_wrapper_active(
                astrna_group_context_remove_session,
                original_remove_session,
            )
            module_cls._remove_session_wrapper = astrna_group_context_remove_session
            group_chat_context_cls.remove_session = astrna_group_context_remove_session

        module_cls._active_module = self
        self._installed = True
        self._handoff.install()
        self.rebind_conversation_callbacks()
        self.resume_pending_deletions()
        if self.provider_id:
            self._log("info", "AstrNa 已启用群聊上下文优化。")
        elif not self._empty_provider_logged:
            self._log(
                "info",
                "AstrNa 已启用群聊上下文优化，但尚未选择压缩模型，本轮仅注入最近群聊兜底上下文。",
            )
            self._empty_provider_logged = True
        return True

    def terminate(self) -> None:
        self._handoff.terminate()
        self.cancel_pending_operations()
        module_cls = type(self)
        if self._installed and module_cls._active_module is self:
            module_cls.restore_patch()
        self._installed = False

    @classmethod
    def restore_patch(cls) -> None:
        owner_module = cls._active_module
        conversation_manager = getattr(
            getattr(owner_module, "context", None),
            "conversation_manager",
            None,
        )
        mark_wrapper_inactive(cls._on_req_llm_wrapper)
        mark_wrapper_inactive(cls._handle_message_wrapper)
        mark_wrapper_inactive(cls._remove_session_wrapper)
        mark_wrapper_inactive(cls._clear_session_wrapper)
        mark_wrapper_inactive(cls._clear_platform_wrapper)
        for manager, attribute, original, wrapped in cls._callback_bindings:
            if same_callable(getattr(manager, attribute, None), wrapped):
                setattr(manager, attribute, original)
        cls._callback_bindings.clear()
        if cls._group_chat_context_cls is not None and cls._original_on_req_llm is not None:
            current = getattr(cls._group_chat_context_cls, "on_req_llm", None)
            if same_callable(current, cls._on_req_llm_wrapper):
                cls._group_chat_context_cls.on_req_llm = unwrap_inactive_wrapper(
                    cls._original_on_req_llm,
                )
        if cls._group_chat_context_cls is not None and cls._original_handle_message is not None:
            current = getattr(cls._group_chat_context_cls, "handle_message", None)
            if same_callable(current, cls._handle_message_wrapper):
                cls._group_chat_context_cls.handle_message = unwrap_inactive_wrapper(
                    cls._original_handle_message,
                )
        if cls._group_chat_context_cls is not None and cls._original_remove_session is not None:
            current = getattr(cls._group_chat_context_cls, "remove_session", None)
            if same_callable(current, cls._remove_session_wrapper):
                cls._group_chat_context_cls.remove_session = unwrap_inactive_wrapper(
                    cls._original_remove_session,
                )
        for method, original_attr, wrapper_attr, callback_attr in (
            (
                "clear_session",
                "_original_clear_session",
                "_clear_session_wrapper",
                "on_current_conversation_deleted",
            ),
            (
                "clear_platform",
                "_original_clear_platform",
                "_clear_platform_wrapper",
                "on_platform_conversations_deleted",
            ),
        ):
            original = getattr(cls, original_attr)
            wrapper = getattr(cls, wrapper_attr)
            if cls._group_chat_context_cls is not None and original is not None:
                current = getattr(cls._group_chat_context_cls, method, None)
                if same_callable(current, wrapper):
                    setattr(
                        cls._group_chat_context_cls,
                        method,
                        unwrap_inactive_wrapper(original),
                    )
                callback = getattr(conversation_manager, callback_attr, None)
                callback_owner = getattr(callback, "__self__", None)
                if (
                    isinstance(callback_owner, cls._group_chat_context_cls)
                    and getattr(callback, "__func__", callback) is wrapper
                ):
                    setattr(
                        conversation_manager,
                        callback_attr,
                        original.__get__(callback_owner, cls._group_chat_context_cls),
                    )
        cls._group_chat_context_cls = None
        cls._original_on_req_llm = None
        cls._original_handle_message = None
        cls._original_remove_session = None
        cls._original_clear_session = None
        cls._original_clear_platform = None
        cls._on_req_llm_wrapper = None
        cls._handle_message_wrapper = None
        cls._remove_session_wrapper = None
        cls._clear_session_wrapper = None
        cls._clear_platform_wrapper = None
        cls._active_module = None

    async def optimize_on_req_llm(
        self,
        group_context: Any,
        event: Any,
        req: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> Any:
        lifecycle_token = lifecycle_token or self.capture_lifecycle_token()
        if event_requests_stop(event):
            self._release_request_activity_if_stopped(event)
            return None
        if not self.is_lifecycle_token_current(lifecycle_token):
            return None

        current_identity = build_current_message_identity(event, req)
        req_state = self._register_pending_request(
            group_context,
            event,
            req,
            current_identity=current_identity,
            lifecycle_token=lifecycle_token,
        )
        keep_subscription = False
        try:
            if not self._handoff.request_is_current(req_state):
                return None
            records = await self._build_initial_records(
                group_context,
                event,
                req,
                req_state,
                lifecycle_token=lifecycle_token,
            )
            if event_requests_stop(event):
                self._release_request_activity_if_stopped(event)
                return None
            if not self.is_lifecycle_token_current(lifecycle_token):
                return None
            if not self._handoff.request_is_current(req_state):
                return None
            if not records:
                # 初始窗口为空：不调用压缩模型，但保留触发后新增收集订阅。
                keep_subscription = True
                return None
            keep_subscription = await self._optimize_with_initial_records(
                group_context,
                event,
                req,
                records,
                current_identity,
                lifecycle_token=lifecycle_token,
                req_state=req_state,
            )
        finally:
            if not keep_subscription:
                self._discard_pending_request(req_state)
        return None

    async def _build_initial_records(
        self,
        group_context: Any,
        event: Any,
        req: Any,
        req_state: Any,
        *,
        lifecycle_token: StopAwareScopeToken,
    ) -> list[str]:
        """优先使用入站边界固定的初始快照，无边界时走既有读取。"""
        if req_state is not None:
            if not self._handoff.request_is_current(req_state):
                return []
            await self.restore_group_context(
                group_context,
                event,
                lifecycle_token=lifecycle_token,
            )
            if event_requests_stop(event) or not self.is_lifecycle_token_current(
                lifecycle_token,
            ) or not self._handoff.request_is_current(req_state):
                return []
            snapshot = self._handoff.build_initial_snapshot(
                group_context,
                event,
                req_state,
            )
            if snapshot is not None:
                return snapshot
        selection = await self.build_rolling_group_context_selection(
            group_context,
            event,
            lifecycle_token=lifecycle_token,
        )
        return selection.records

    async def _optimize_with_initial_records(
        self,
        group_context: Any,
        event: Any,
        req: Any,
        records: list[str],
        current_identity: CurrentMessageIdentity,
        *,
        lifecycle_token: StopAwareScopeToken,
        req_state: Any = None,
    ) -> bool:
        """按固定初始窗口注入兜底和可选摘要；返回值表示是否保留新增收集订阅。"""
        fallback_records = records[-GROUP_CONTEXT_FALLBACK_RECENT_RECORDS:]
        fallback_part = create_temp_text_part(
            build_fallback_context_text(
                fallback_records,
                current_identity=current_identity,
            ),
        )
        if event_requests_stop(event):
            self._release_request_activity_if_stopped(event)
            return False
        if not self.is_lifecycle_token_current(lifecycle_token):
            return False
        if not self._handoff.request_is_current(req_state):
            return False

        provider = self.resolve_compress_provider(group_context)
        if provider is None:
            if event_requests_stop(event):
                self._release_request_activity_if_stopped(event)
                return False
            if not self.is_lifecycle_token_current(lifecycle_token):
                return False
            if not self._handoff.request_is_current(req_state):
                return False
            ensure_extra_user_content_parts(req).append(fallback_part)
            return True

        # 同一份预裁剪历史既用于提示词构造，也用于回显的精确比对。
        main_history_contexts = self.prepare_main_history_contexts(
            group_context,
            event,
            req,
        )
        prompt = build_compression_prompt(
            current_message_info=format_current_message_identity(current_identity),
            main_history=format_contexts(main_history_contexts),
            group_context=format_group_history_block(records),
        )
        if event_requests_stop(event):
            self._release_request_activity_if_stopped(event)
            return False
        if not self.is_lifecycle_token_current(lifecycle_token):
            return False
        if not self._handoff.request_is_current(req_state):
            return False

        compression_result = await self.compress_with_provider(
            provider,
            prompt,
            event,
            lifecycle_token=lifecycle_token,
        )
        if compression_result.status != STOP_AWARE_COMPLETED:
            if compression_result.status == STOP_AWARE_EVENT_STOPPED:
                self._release_request_activity_if_stopped(event)
            return False

        compressed = str(compression_result.value or "")
        parts = [fallback_part]
        if is_valid_compression_output(
            compressed,
            known_identity_texts=extract_astrna_identity_texts(
                main_history_contexts
            ),
        ):
            parts.append(
                create_temp_text_part(
                    build_injected_context_text(
                        compressed,
                        current_identity=current_identity,
                    ),
                )
            )
        if event_requests_stop(event):
            self._release_request_activity_if_stopped(event)
            return False
        if not self.is_lifecycle_token_current(lifecycle_token):
            return False
        if not self._handoff.request_is_current(req_state):
            return False

        # 最后一次检查和提交之间不允许 await，避免 stop 后写入半成品。
        ensure_extra_user_content_parts(req).extend(parts)
        if len(parts) == 1:
            return True
        self._log(
            "debug",
            "AstrNa 已压缩群聊上下文: session=%s",
            getattr(event, "unified_msg_origin", ""),
        )
        return True

    def _register_pending_request(
        self,
        group_context: Any,
        event: Any,
        req: Any,
        *,
        current_identity: CurrentMessageIdentity,
        lifecycle_token: StopAwareScopeToken,
    ) -> Any:
        """为本次请求登记触发后新增收集；失败时退化为仅保留既有压缩。"""
        if not self.is_lifecycle_token_current(lifecycle_token):
            return None
        if not self._handoff.supports_handoff:
            return None
        try:
            return self._handoff.register_request(
                group_context,
                event,
                req,
                identity_text=format_current_message_identity(current_identity),
            )
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 登记群聊新增消息收集失败: %s", exc)
            return None

    def _discard_pending_request(self, req_state: Any) -> None:
        if req_state is None:
            return
        try:
            self._handoff.discard_request(req_state)
        except Exception:  # noqa: BLE001
            pass

    def publish_native_record(self, group_context: Any, event: Any) -> None:
        """原生记录完成后立即发布新增记录，调用方保证此后没有 await。"""
        try:
            self._handoff.publish_native_record(group_context, event)
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 发布群聊新增记录失败: %s", exc)

    def invalidate_group_session(self, group_context: Any, umo: str) -> None:
        """会话移除时同步作废本会话的观察与订阅。"""
        try:
            self._handoff.invalidate_session(group_context, umo)
        except Exception:  # noqa: BLE001
            pass

    def rebind_conversation_callbacks(self) -> None:
        manager = getattr(self.context, "conversation_manager", None)
        group_cls = type(self)._group_chat_context_cls
        if manager is None or group_cls is None:
            return
        for attribute, method, original_attr, wrapper_attr in (
            (
                "on_current_conversation_deleted",
                "clear_session",
                "_original_clear_session",
                "_clear_session_wrapper",
            ),
            (
                "on_platform_conversations_deleted",
                "clear_platform",
                "_original_clear_platform",
                "_clear_platform_wrapper",
            ),
        ):
            current = getattr(manager, attribute, None)
            owner = getattr(current, "__self__", None)
            original = getattr(type(self), original_attr)
            wrapper = getattr(type(self), wrapper_attr)
            current_func = getattr(current, "__func__", current)
            unwrapped = unwrap_inactive_wrapper(current)
            stale_own_wrapper = (
                current_func is not original
                and getattr(current_func, "_astrna_group_context_optimizer_patch", False)
                and not is_wrapper_active(current)
                and getattr(unwrapped, "__func__", unwrapped) is original
            )
            if (
                owner is None
                or not isinstance(owner, group_cls)
                or (current_func is not original and not stale_own_wrapper)
                or getattr(wrapper, "__func__", wrapper) is None
            ):
                continue
            wrapped = getattr(owner, method)
            if getattr(wrapped, "__func__", wrapped) is not wrapper:
                continue
            setattr(manager, attribute, wrapped)
            type(self)._callback_bindings.append(
                (
                    manager,
                    attribute,
                    original.__get__(owner, group_cls),
                    wrapped,
                ),
            )

    @classmethod
    def next_deletion_token(cls) -> int:
        cls._deletion_sequence += 1
        return cls._deletion_sequence

    def begin_group_session(self, umo: str) -> None:
        cls = type(self)
        platform_id = umo.partition(":")[0]
        barrier = max(
            cls._session_deletion_generations.get(umo, 0),
            cls._platform_deletion_generations.get(platform_id, 0),
        )
        current = cls._session_generations.get(umo)
        if current is None or current <= barrier:
            cls._session_generations[umo] = cls.next_deletion_token()

    def mark_session_deleted(self, group_context: Any, umo: str) -> int:
        cls = type(self)
        token = cls.next_deletion_token()
        cls._session_generations[umo] = token
        cls._session_deletion_generations[umo] = token
        cls._pending_session_deletions[umo] = token
        self.invalidate_group_session(group_context, umo)
        return token

    def mark_platform_deleted(self, platform_id: str) -> int:
        cls = type(self)
        token = cls.next_deletion_token()
        cls._platform_deletion_generations[platform_id] = token
        cls._pending_platform_deletions[platform_id] = token
        self._handoff.invalidate_platform(platform_id)
        return token

    def resume_pending_deletions(self) -> None:
        for umo, token in tuple(type(self)._pending_session_deletions.items()):
            self.schedule_session_deletion(umo, token)
        for platform_id, token in tuple(type(self)._pending_platform_deletions.items()):
            self.schedule_platform_deletion(platform_id, token)

    def schedule_session_deletion(self, umo: str, token: int) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.register_deletion_task(
            loop,
            self.delete_session_after_clear(umo, token),
        )

    def schedule_platform_deletion(self, platform_id: str, token: int) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.register_deletion_task(
            loop,
            self.delete_platform_after_clear(platform_id, token),
        )

    def register_deletion_task(self, loop: asyncio.AbstractEventLoop, operation: Any) -> None:
        cls = type(self)
        task = loop.create_task(operation)
        cls._deletion_tasks.add(task)

        def finished(completed: asyncio.Task) -> None:
            cls._deletion_tasks.discard(completed)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                self._log("debug", "AstrNa 删除持久化群聊上下文失败: %s", error)

        task.add_done_callback(finished)

    def _session_is_pending_deleted(self, umo: str) -> bool:
        cls = type(self)
        clean_write = cls._clean_session_writes.get(umo, 0)
        session_token = cls._pending_session_deletions.get(umo)
        platform_token = cls._pending_platform_deletions.get(umo.partition(":")[0])
        return any(
            token is not None and clean_write <= token
            for token in (session_token, platform_token)
        )

    def _session_write_allowed(self, umo: str, generation: int) -> bool:
        cls = type(self)
        if generation != cls._session_generations.get(umo, 0):
            return False
        barrier = max(
            cls._session_deletion_generations.get(umo, 0),
            cls._platform_deletion_generations.get(umo.partition(":")[0], 0),
        )
        return not barrier or generation > barrier

    async def delete_session_after_clear(self, umo: str, token: int) -> None:
        async with self.get_session_persistence_lock(umo):
            if type(self)._pending_session_deletions.get(umo) != token:
                return
            await self.remove_persisted_session(umo, deletion_token=token)

    async def delete_platform_after_clear(self, platform_id: str, token: int) -> None:
        if type(self)._pending_platform_deletions.get(platform_id) != token:
            return
        async with self._persisted_state_lock:
            if type(self)._pending_platform_deletions.get(platform_id) != token:
                return
            state = await self._ensure_persisted_state_loaded_locked()
            if (
                self._persisted_state_read_failed
                or type(self)._pending_platform_deletions.get(platform_id) != token
            ):
                return
            sessions = dict(get_config_value(state, "sessions", {}))
            for umo in tuple(sessions):
                if (
                    umo.partition(":")[0] == platform_id
                    and type(self)._session_generations.get(umo, 0) <= token
                ):
                    sessions.pop(umo, None)
            state["sessions"] = sessions
            saved = await self._save_persisted_state_locked(state)
        if saved and type(self)._pending_platform_deletions.get(platform_id) == token:
            type(self)._pending_platform_deletions.pop(platform_id, None)

    async def persist_group_context(
        self,
        group_context: Any,
        event: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> None:
        lifecycle_token = lifecycle_token or self.capture_lifecycle_token()
        if event_requests_stop(event):
            return
        if not self.is_lifecycle_token_current(lifecycle_token):
            return
        if not self._handoff.event_is_current(event):
            return
        umo = getattr(event, "unified_msg_origin", "")
        if not umo:
            return

        try:
            async with self.get_session_persistence_lock(umo):
                lock_getter = getattr(group_context, "_get_lock", None)
                group_lock = lock_getter(umo) if callable(lock_getter) else None

                def build_snapshot_locked() -> dict[str, Any] | None:
                    return self.build_group_context_snapshot(group_context, event, umo)

                if group_lock is None:
                    snapshot = build_snapshot_locked()
                else:
                    async with group_lock:
                        snapshot = build_snapshot_locked()
                if (
                    snapshot is not None
                    and not event_requests_stop(event)
                    and self.is_lifecycle_token_current(lifecycle_token)
                ):
                    await self.put_persisted_session(
                        umo,
                        snapshot,
                        event=event,
                        lifecycle_token=lifecycle_token,
                    )
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 持久化群聊上下文失败: %s", exc)

    async def restore_group_context(
        self,
        group_context: Any,
        event: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> None:
        lifecycle_token = lifecycle_token or self.capture_lifecycle_token()
        if event_requests_stop(event):
            return
        if not self.is_lifecycle_token_current(lifecycle_token):
            return
        if not self._handoff.event_is_current(event):
            return
        umo = getattr(event, "unified_msg_origin", "")
        if not umo:
            return

        try:
            async with self.get_session_persistence_lock(umo):
                session = await self.get_persisted_session(
                    umo,
                    event=event,
                    lifecycle_token=lifecycle_token,
                )
                if event_requests_stop(event) or not self.is_lifecycle_token_current(
                    lifecycle_token,
                ) or not self._handoff.event_is_current(event):
                    return
                records = sanitize_string_list(
                    get_config_value(session, "records", []),
                )
                if not records:
                    return

                record_ids = sanitize_string_list(
                    get_config_value(session, "record_ids", []),
                )
                if len(record_ids) != len(records):
                    record_ids = build_fallback_record_ids(len(records))

                max_cnt = self.resolve_group_message_max_cnt(group_context, event)
                records = records[-max_cnt:]
                record_ids = record_ids[-len(records) :]
                lock_getter = getattr(group_context, "_get_lock", None)
                group_lock = lock_getter(umo) if callable(lock_getter) else None

                def restore_locked() -> bool:
                    if event_requests_stop(event) or not self.is_lifecycle_token_current(
                        lifecycle_token,
                    ) or not self._handoff.event_is_current(event):
                        return False
                    raw_map = getattr(group_context, "raw_records", None)
                    ids_map = getattr(group_context, "_record_ids", None)
                    if raw_map is None:
                        return False
                    if hasattr(raw_map, "get") and raw_map.get(umo):
                        return False
                    raw_map[umo] = deque(records)
                    if ids_map is not None:
                        ids_map[umo] = deque(record_ids)
                    return True

                if group_lock is None:
                    restored = restore_locked()
                else:
                    async with group_lock:
                        restored = restore_locked()
            if not restored:
                return
            self._log(
                "debug",
                "AstrNa 已从 KV 恢复群聊上下文: session=%s, records=%s",
                umo,
                len(records),
            )
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 恢复群聊上下文失败: %s", exc)

    async def delete_persisted_group_context(
        self,
        event: Any,
        *,
        lock_held: bool = False,
        deletion_token: int | None = None,
    ) -> None:
        umo = getattr(event, "unified_msg_origin", "")
        if not umo:
            return
        try:
            if lock_held:
                await self.remove_persisted_session(
                    umo,
                    deletion_token=deletion_token,
                )
            else:
                async with self.get_session_persistence_lock(umo):
                    await self.remove_persisted_session(
                        umo,
                        deletion_token=deletion_token,
                    )
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 删除持久化群聊上下文失败: %s", exc)

    def get_session_persistence_lock(self, umo: str) -> asyncio.Lock:
        lock = self._session_persistence_locks.get(umo)
        if lock is None:
            lock = asyncio.Lock()
            self._session_persistence_locks[umo] = lock
        return lock

    def build_group_context_snapshot(
        self,
        group_context: Any,
        event: Any,
        umo: str,
    ) -> dict[str, Any] | None:
        raw_records = getattr(group_context, "raw_records", None)
        records = raw_records.get(umo) if hasattr(raw_records, "get") else None
        if not records:
            return None

        record_ids_map = getattr(group_context, "_record_ids", None)
        record_ids = (
            record_ids_map.get(umo)
            if hasattr(record_ids_map, "get")
            else None
        )
        record_list = sanitize_string_list(list(records))
        if not record_list:
            return None

        id_list = sanitize_string_list(list(record_ids) if record_ids else [])
        if len(id_list) != len(record_list):
            id_list = build_fallback_record_ids(len(record_list))

        max_cnt = self.resolve_group_message_max_cnt(group_context, event)
        record_list = record_list[-max_cnt:]
        id_list = id_list[-len(record_list) :]
        return {
            "records": record_list,
            "record_ids": id_list,
            "updated_at": int(time.time()),
        }

    def resolve_group_message_max_cnt(self, group_context: Any, event: Any) -> int:
        cfg_getter = getattr(group_context, "cfg", None)
        if callable(cfg_getter):
            try:
                cfg = cfg_getter(event)
                max_cnt = parse_positive_int_setting(
                    get_config_value(cfg, "group_message_max_cnt", None),
                )
                if max_cnt is not None:
                    return max_cnt
            except Exception:  # noqa: BLE001
                pass
        return 300

    def _persistence_operation_current(
        self,
        *,
        event: Any | None = None,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> bool:
        if event is not None and event_requests_stop(event):
            return False
        if event is not None and not self._handoff.event_is_current(event):
            return False
        if lifecycle_token is not None and not self.is_lifecycle_token_current(
            lifecycle_token,
        ):
            return False
        return True

    async def get_persisted_session(
        self,
        umo: str,
        *,
        event: Any | None = None,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> dict[str, Any] | None:
        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ) or self._session_is_pending_deleted(umo):
            return None
        async with self._persisted_state_lock:
            if not self._persistence_operation_current(
                event=event,
                lifecycle_token=lifecycle_token,
            ) or self._session_is_pending_deleted(umo):
                return None
            state = await self._ensure_persisted_state_loaded_locked(
                event=event,
                lifecycle_token=lifecycle_token,
            )
            if not self._persistence_operation_current(
                event=event,
                lifecycle_token=lifecycle_token,
            ) or self._session_is_pending_deleted(umo):
                return None
            sessions = get_config_value(state, "sessions", {})
            if isinstance(sessions, dict):
                session = sessions.get(umo)
                if isinstance(session, dict):
                    return normalize_persisted_session(session)
        return None

    async def put_persisted_session(
        self,
        umo: str,
        session: dict[str, Any],
        *,
        event: Any | None = None,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> None:
        generation = type(self)._session_generations.get(umo, 0)
        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ) or not self._session_write_allowed(umo, generation):
            return
        async with self._persisted_state_lock:
            if not self._persistence_operation_current(
                event=event,
                lifecycle_token=lifecycle_token,
            ) or not self._session_write_allowed(umo, generation):
                return
            state = await self._ensure_persisted_state_loaded_locked(
                event=event,
                lifecycle_token=lifecycle_token,
            )
            if not self._persistence_operation_current(
                event=event,
                lifecycle_token=lifecycle_token,
            ) or not self._session_write_allowed(umo, generation):
                return
            sessions = get_config_value(state, "sessions", {})
            if not isinstance(sessions, dict):
                sessions = {}
            sessions = dict(sessions)
            sessions[umo] = session
            state["sessions"] = trim_persisted_sessions(sessions)
            if not self._persistence_operation_current(
                event=event,
                lifecycle_token=lifecycle_token,
            ) or not self._session_write_allowed(umo, generation):
                return
            saved = await self._save_persisted_state_locked(
                state,
                event=event,
                lifecycle_token=lifecycle_token,
                allow_pending={umo},
            )
            if saved and self._session_write_allowed(umo, generation):
                cls = type(self)
                cls._clean_session_writes[umo] = generation
                pending = cls._pending_session_deletions.get(umo)
                if pending is not None and pending < generation:
                    cls._pending_session_deletions.pop(umo, None)

    def _session_deletion_still_valid(
        self,
        umo: str,
        deletion_token: int | None,
    ) -> bool:
        if deletion_token is None:
            return True
        cls = type(self)
        if cls._clean_session_writes.get(umo, 0) > deletion_token:
            if cls._pending_session_deletions.get(umo) == deletion_token:
                cls._pending_session_deletions.pop(umo, None)
            return False
        return cls._pending_session_deletions.get(umo) == deletion_token

    async def remove_persisted_session(
        self,
        umo: str,
        *,
        deletion_token: int | None = None,
    ) -> None:
        async with self._persisted_state_lock:
            if not self._session_deletion_still_valid(umo, deletion_token):
                return
            state = await self._ensure_persisted_state_loaded_locked()
            if (
                self._persisted_state_read_failed
                or not self._session_deletion_still_valid(umo, deletion_token)
            ):
                return
            sessions = dict(get_config_value(state, "sessions", {}))
            sessions.pop(umo, None)
            state["sessions"] = sessions
            saved = await self._save_persisted_state_locked(state)
        if saved and (
            deletion_token is None
            or type(self)._pending_session_deletions.get(umo) == deletion_token
        ):
            type(self)._pending_session_deletions.pop(umo, None)

    async def ensure_persisted_state_loaded(self) -> dict[str, Any]:
        async with self._persisted_state_lock:
            return await self._ensure_persisted_state_loaded_locked()

    async def _ensure_persisted_state_loaded_locked(
        self,
        *,
        event: Any | None = None,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> dict[str, Any]:
        if self._persisted_state_loaded:
            return self._persisted_state

        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ):
            return self._persisted_state

        getter = getattr(self.kv_store, "get_kv_data", None)
        if not callable(getter):
            self._persisted_state_loaded = True
            self._handoff.resolve_persisted_history(self._persisted_state["sessions"])
            return self._persisted_state

        try:
            state = await getter(GROUP_CONTEXT_PERSISTENCE_KEY, None)
        except Exception as exc:  # noqa: BLE001
            self._persisted_state_read_failed = True
            self._log("debug", "AstrNa 读取持久化群聊上下文失败: %s", exc)
            return self._persisted_state

        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ):
            return self._persisted_state

        self._persisted_state = normalize_persisted_state(state)
        sessions = get_config_value(self._persisted_state, "sessions", {})
        self._persisted_state["sessions"] = {
            key: value
            for key, value in sessions.items()
            if not self._session_is_pending_deleted(key)
        }
        self._persisted_state_read_failed = False
        self._persisted_state_loaded = True
        self._handoff.resolve_persisted_history(self._persisted_state["sessions"])
        return self._persisted_state

    async def save_persisted_state(self, state: dict[str, Any]) -> None:
        async with self._persisted_state_lock:
            await self._save_persisted_state_locked(state)

    async def _save_persisted_state_locked(
        self,
        state: dict[str, Any],
        *,
        event: Any | None = None,
        lifecycle_token: StopAwareScopeToken | None = None,
        allow_pending: set[str] | None = None,
    ) -> bool:
        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ):
            return False
        self._persisted_state = normalize_persisted_state(state)
        allowed = allow_pending or set()
        sessions = get_config_value(self._persisted_state, "sessions", {})
        self._persisted_state["sessions"] = {
            key: value
            for key, value in sessions.items()
            if key in allowed or not self._session_is_pending_deleted(key)
        }
        putter = getattr(self.kv_store, "put_kv_data", None)
        if not callable(putter):
            return True
        if not self._persistence_operation_current(
            event=event,
            lifecycle_token=lifecycle_token,
        ):
            return False
        try:
            await putter(GROUP_CONTEXT_PERSISTENCE_KEY, self._persisted_state)
        except Exception as exc:  # noqa: BLE001
            self._log("debug", "AstrNa 写入持久化群聊上下文失败: %s", exc)
            return False
        return True

    def prepare_main_history_contexts(
        self,
        group_context: Any,
        event: Any,
        req: Any,
    ) -> Any:
        contexts = getattr(req, "contexts", None)
        if not isinstance(contexts, list):
            return contexts

        truncation = self.resolve_context_truncation_settings(group_context, event)
        if truncation is None:
            return contexts

        max_context_length, dequeue_context_length = truncation
        trimmed = truncate_contexts_by_turns(
            list(contexts),
            keep_most_recent_turns=max_context_length,
            drop_turns=dequeue_context_length,
        )
        if len(trimmed) != len(contexts):
            self._log(
                "debug",
                "AstrNa 已按 AstrBot 当前上下文轮次设置预裁剪压缩模型主会话历史: before=%s, after=%s",
                len(contexts),
                len(trimmed),
            )
        return trimmed

    def resolve_context_truncation_settings(
        self,
        group_context: Any,
        event: Any,
    ) -> tuple[int, int] | None:
        for context in (self.context, getattr(group_context, "context", None)):
            config = get_context_config(context, event)
            if config is None:
                continue
            # AstrBot 4.30 起主 Agent 配置迁移到 agent.config.compression，
            # 4.28/4.29 位于 agent_runner.config.compression，再早位于 provider_settings。
            for section_key in ("agent", "agent_runner"):
                compression = get_config_value(
                    get_config_value(
                        get_config_value(config, section_key, None),
                        "config",
                        None,
                    ),
                    "compression",
                    None,
                )
                truncation = parse_context_truncation_values(
                    get_config_value(compression, "max_turns", None),
                    get_config_value(compression, "trim_turns", 1),
                )
                if truncation is not None:
                    return truncation
            # 旧版 AstrBot 的轮次配置位于 provider_settings
            truncation = parse_context_truncation_settings(
                get_config_value(config, "provider_settings", None),
            )
            if truncation is not None:
                return truncation
        return None

    async def build_rolling_group_context(
        self,
        group_context: Any,
        event: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> str:
        selection = await self.build_rolling_group_context_selection(
            group_context,
            event,
            lifecycle_token=lifecycle_token,
        )
        if not selection.records:
            return ""
        return format_group_history_block(selection.records)

    async def build_rolling_group_context_selection(
        self,
        group_context: Any,
        event: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> RollingGroupContextSelection:
        lifecycle_token = lifecycle_token or self.capture_lifecycle_token()
        umo = getattr(event, "unified_msg_origin", "")
        if event_requests_stop(event):
            return RollingGroupContextSelection([])
        if not self.is_lifecycle_token_current(lifecycle_token):
            return RollingGroupContextSelection([])
        await self.restore_group_context(
            group_context,
            event,
            lifecycle_token=lifecycle_token,
        )
        if event_requests_stop(event):
            return RollingGroupContextSelection([])
        if not self.is_lifecycle_token_current(lifecycle_token):
            return RollingGroupContextSelection([])
        record_id = get_event_extra(event, "_group_context_record_id", None)
        prompt_idx = get_event_extra(event, "_group_context_raw_idx", -1)

        lock_getter = getattr(group_context, "_get_lock", None)
        if callable(lock_getter):
            lock = lock_getter(umo)
        else:
            lock = None

        async def read_records() -> list[str]:
            return self._read_rolling_group_context_records_locked(
                group_context,
                umo,
                record_id,
                prompt_idx,
            )

        if lock is None:
            return RollingGroupContextSelection(await read_records())

        async with lock:
            if event_requests_stop(event) or not self.is_lifecycle_token_current(
                lifecycle_token,
            ):
                return RollingGroupContextSelection([])
            return RollingGroupContextSelection(await read_records())

    def _read_rolling_group_context_locked(
        self,
        group_context: Any,
        umo: str,
        record_id: Any,
        prompt_idx: Any,
    ) -> str:
        records = self._read_rolling_group_context_records_locked(
            group_context,
            umo,
            record_id,
            prompt_idx,
        )
        if not records:
            return ""
        return format_group_history_block(records)

    def _read_rolling_group_context_records_locked(
        self,
        group_context: Any,
        umo: str,
        record_id: Any,
        prompt_idx: Any,
    ) -> list[str]:
        raw_records = getattr(group_context, "raw_records", None)
        records = raw_records.get(umo) if hasattr(raw_records, "get") else None
        if not records:
            return []

        raw_list = list(records)
        record_ids_map = getattr(group_context, "_record_ids", None)
        record_ids = record_ids_map.get(umo) if hasattr(record_ids_map, "get") else None
        id_list = list(record_ids) if record_ids else []

        has_marker = isinstance(record_id, str) or (
            isinstance(prompt_idx, int) and prompt_idx >= 0
        )
        if not has_marker:
            return raw_list

        if isinstance(record_id, str) and record_id in id_list:
            prompt_idx = id_list.index(record_id)

        if not isinstance(prompt_idx, int) or prompt_idx < 0 or prompt_idx >= len(raw_list):
            return []

        records_to_inject = raw_list[:prompt_idx]
        if not records_to_inject:
            return []
        return records_to_inject

    def resolve_compress_provider(self, group_context: Any) -> Any | None:
        provider_id = self.provider_id
        if not provider_id:
            return None

        for context in (self.context, getattr(group_context, "context", None)):
            get_provider_by_id = getattr(context, "get_provider_by_id", None)
            if not callable(get_provider_by_id):
                continue
            try:
                provider = get_provider_by_id(provider_id)
            except Exception as exc:  # noqa: BLE001
                self._log(
                    "debug",
                    "AstrNa 获取群聊上下文压缩模型失败: provider_id=%s, error=%s",
                    provider_id,
                    exc,
                )
                continue
            if provider is not None and callable(getattr(provider, "text_chat", None)):
                return provider
        return None

    async def compress_with_provider(
        self,
        provider: Any,
        prompt: str,
        event: Any,
        *,
        lifecycle_token: StopAwareScopeToken | None = None,
    ) -> StopAwareResult[str]:
        lifecycle_token = lifecycle_token or self.capture_lifecycle_token()
        text_chat = getattr(provider, "text_chat", None)
        if not callable(text_chat):
            return StopAwareResult(STOP_AWARE_COMPLETED, "")
        try:
            result = await self._stop_scope.run(
                event,
                lambda: text_chat(
                    prompt=prompt,
                    session_id=f"astrna_group_context_{uuid.uuid4().hex}",
                    contexts=[],
                    persist=False,
                ),
                timeout=GROUP_CONTEXT_COMPRESS_TIMEOUT_SECONDS,
                token=lifecycle_token,
            )
            if result.status != STOP_AWARE_COMPLETED:
                return StopAwareResult(result.status)
            response = result.value
        except asyncio.TimeoutError as exc:
            self._log(
                "debug",
                "AstrNa 群聊上下文压缩失败，保留最多 20 条初始兜底及可确认新增: %s",
                exc,
            )
            return StopAwareResult(STOP_AWARE_COMPLETED, "")
        except Exception as exc:  # noqa: BLE001
            self._log(
                "debug",
                "AstrNa 群聊上下文压缩失败，保留最多 20 条初始兜底及可确认新增: %s",
                exc,
            )
            return StopAwareResult(STOP_AWARE_COMPLETED, "")
        return StopAwareResult(
            STOP_AWARE_COMPLETED,
            str(getattr(response, "completion_text", "") or "").strip(),
        )

    def _log(self, level: str, *args: Any) -> None:
        log = getattr(self.logger, level, None)
        if callable(log):
            log(*args)


def ensure_extra_user_content_parts(req: Any) -> list[Any]:
    parts = getattr(req, "extra_user_content_parts", None)
    if not isinstance(parts, list):
        req.extra_user_content_parts = []
        parts = req.extra_user_content_parts
    return parts


def format_group_history_block(records: list[str]) -> str:
    return GROUP_CONTEXT_BLOCK_HEADER + "\n".join(records) + GROUP_CONTEXT_BLOCK_FOOTER


def get_event_extra(event: Any, key: str, default: Any = None) -> Any:
    getter = getattr(event, "get_extra", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                value = getter(key)
            except Exception:  # noqa: BLE001
                return default
            return default if value is None else value
        except Exception:  # noqa: BLE001
            return default

    extra = getattr(event, "extra", None)
    if isinstance(extra, dict):
        return extra.get(key, default)
    return default


def create_temp_text_part(text: str) -> Any:
    try:
        from astrbot.core.agent.message import TextPart
    except Exception:
        part = type("AstrNaGroupContextTempTextPart", (), {})()
        part.type = "text"
        part.text = text
        return mark_part_as_temp(part)

    try:
        part = TextPart(text=text)
    except Exception:
        part = type("AstrNaGroupContextTempTextPart", (), {})()
        part.type = "text"
        part.text = text
    return mark_part_as_temp(part)


def mark_part_as_temp(part: Any) -> Any:
    marker = getattr(part, "mark_as_temp", None)
    if callable(marker):
        try:
            marked = marker()
            if marked is not None:
                part = marked
        except Exception:  # noqa: BLE001
            pass
    try:
        setattr(part, "_is_temp", True)
        setattr(part, "_no_save", True)
    except Exception:  # noqa: BLE001
        pass
    return part


def extract_current_message(event: Any, req: Any) -> str:
    prompt = getattr(req, "prompt", None)
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    message_str = getattr(event, "message_str", None)
    if isinstance(message_str, str) and message_str.strip():
        return message_str.strip()
    return "（当前待回复消息为空或只有媒体内容）"


def build_current_message_identity(event: Any, req: Any) -> CurrentMessageIdentity:
    return CurrentMessageIdentity(
        message=extract_current_message(event, req),
        sender_id=extract_event_value(
            event,
            "get_sender_id",
            ("message_obj", "sender", "user_id"),
            ("message_obj", "sender_id"),
        ),
        sender_name=extract_event_value(
            event,
            "get_sender_name",
            ("message_obj", "sender", "nickname"),
            ("message_obj", "sender_name"),
        ),
        group_id=extract_event_value(
            event,
            "get_group_id",
            ("message_obj", "group_id"),
        ),
        group_name=extract_event_value(
            event,
            None,
            ("message_obj", "group", "group_name"),
            ("message_obj", "group_name"),
        ),
        unified_msg_origin=sanitize_text_value(
            getattr(event, "unified_msg_origin", None),
        ),
    )


def extract_event_value(
    event: Any,
    method_name: str | None,
    *paths: tuple[str, ...],
) -> str:
    if method_name:
        method = getattr(event, method_name, None)
        if callable(method):
            try:
                value = method()
            except Exception:  # noqa: BLE001
                value = None
            text = sanitize_text_value(value)
            if text:
                return text

    for path in paths:
        value = event
        for attr in path:
            value = getattr(value, attr, None)
            if value is None:
                break
        text = sanitize_text_value(value)
        if text:
            return text
    return ""


def sanitize_text_value(value: Any) -> str:
    text = str(value or "").strip()
    return text


def format_current_message_identity(identity: CurrentMessageIdentity) -> str:
    lines = [
        "当前触发者就是本轮需要回复的人，不要把历史话题发起人、被引用消息发送者或相关消息发送者误判成当前触发者。",
        f"- 当前触发者昵称：{identity.sender_name or '未知'}",
        f"- 当前触发者用户 ID：{identity.sender_id or '未知'}",
    ]
    if identity.group_id:
        lines.append(f"- 当前群号：{identity.group_id}")
    if identity.group_name:
        lines.append(f"- 当前群名：{identity.group_name}")
    if identity.unified_msg_origin:
        lines.append(f"- 当前 UMO：{identity.unified_msg_origin}")
    lines.append(f"- 当前消息原文：{identity.message}")
    return "\n".join(lines)


def format_contexts(contexts: Any) -> str:
    if not isinstance(contexts, list) or not contexts:
        return "（无主会话历史）"

    lines: list[str] = []
    for item in contexts:
        role = get_context_role(item)
        content = get_context_content(item)
        text = format_context_content(content)
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines).strip() or "（无可读主会话历史）"


def get_context_role(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("role") or "unknown")
    return str(getattr(item, "role", "unknown") or "unknown")


def get_context_content(item: Any) -> Any:
    if isinstance(item, dict):
        return item.get("content")
    return getattr(item, "content", None)


def format_context_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for part in content:
        text = None
        part_type = ""
        if isinstance(part, dict):
            text = part.get("text")
            part_type = str(part.get("type") or "")
        else:
            text = getattr(part, "text", None)
            part_type = str(getattr(part, "type", "") or "")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
        elif part_type:
            parts.append(f"[{part_type}]")
    return "".join(parts).strip()


def get_context_tool_calls(item: Any) -> Any:
    if isinstance(item, dict):
        return item.get("tool_calls")
    return getattr(item, "tool_calls", None)


def parse_context_truncation_settings(settings: Any) -> tuple[int, int] | None:
    return parse_context_truncation_values(
        get_config_value(settings, "max_context_length", None),
        get_config_value(settings, "dequeue_context_length", 1),
    )


def parse_context_truncation_values(
    max_value: Any,
    dequeue_value: Any,
) -> tuple[int, int] | None:
    max_context_length = parse_int_setting(max_value)
    if max_context_length is None:
        return None
    if max_context_length == -1:
        return -1, 1
    if max_context_length <= 0:
        return None

    dequeue_context_length = parse_int_setting(dequeue_value)
    if dequeue_context_length is None:
        dequeue_context_length = 1
    dequeue_context_length = min(max(1, dequeue_context_length), max_context_length - 1)
    if dequeue_context_length <= 0:
        dequeue_context_length = 1
    return max_context_length, dequeue_context_length


def parse_int_setting(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_positive_int_setting(value: Any) -> int | None:
    parsed = parse_int_setting(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def build_empty_persisted_state() -> dict[str, Any]:
    return {
        "version": GROUP_CONTEXT_PERSISTENCE_VERSION,
        "sessions": {},
    }


def normalize_persisted_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, dict):
        return build_empty_persisted_state()

    sessions = get_config_value(state, "sessions", {})
    if not isinstance(sessions, dict):
        sessions = {}

    normalized_sessions: dict[str, dict[str, Any]] = {}
    for umo, session in sessions.items():
        if not isinstance(umo, str) or not isinstance(session, dict):
            continue
        records = sanitize_string_list(get_config_value(session, "records", []))
        if not records:
            continue
        record_ids = sanitize_string_list(get_config_value(session, "record_ids", []))
        if len(record_ids) != len(records):
            record_ids = build_fallback_record_ids(len(records))
        updated_at = parse_int_setting(get_config_value(session, "updated_at", 0)) or 0
        normalized_sessions[umo] = {
            "records": records,
            "record_ids": record_ids,
            "updated_at": updated_at,
        }

    return {
        "version": GROUP_CONTEXT_PERSISTENCE_VERSION,
        "sessions": trim_persisted_sessions(normalized_sessions),
    }


def normalize_persisted_session(session: Any) -> dict[str, Any]:
    normalized = normalize_persisted_state(
        {"sessions": {"session": session}},
    )
    return normalized["sessions"].get("session", {})


def trim_persisted_sessions(sessions: dict[str, Any]) -> dict[str, Any]:
    valid_items = [
        (umo, session)
        for umo, session in sessions.items()
        if isinstance(umo, str) and isinstance(session, dict)
    ]
    valid_items.sort(
        key=lambda item: parse_int_setting(get_config_value(item[1], "updated_at", 0))
        or 0,
        reverse=True,
    )
    return dict(valid_items[:GROUP_CONTEXT_MAX_PERSISTED_SESSIONS])


def sanitize_string_list(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, deque)):
        return []
    result: list[str] = []
    for value in values:
        if isinstance(value, str) and value:
            result.append(value)
    return result


def build_fallback_record_ids(count: int) -> list[str]:
    return [f"astrna_restored_{index}" for index in range(max(0, count))]


def truncate_contexts_by_turns(
    contexts: list[Any],
    *,
    keep_most_recent_turns: int,
    drop_turns: int = 1,
) -> list[Any]:
    if keep_most_recent_turns == -1:
        return contexts

    system_messages, non_system_messages = split_system_rest(contexts)
    if len(non_system_messages) // 2 <= keep_most_recent_turns:
        return contexts

    num_to_keep = keep_most_recent_turns - drop_turns + 1
    if num_to_keep <= 0:
        truncated_contexts = []
    else:
        truncated_contexts = non_system_messages[-num_to_keep * 2 :]

    first_user_index = next(
        (
            index
            for index, item in enumerate(truncated_contexts)
            if get_context_role(item) == "user"
        ),
        None,
    )
    if first_user_index is not None and first_user_index > 0:
        truncated_contexts = truncated_contexts[first_user_index:]

    result = ensure_first_user_message(
        system_messages,
        truncated_contexts,
        contexts,
    )
    return fix_context_tool_message_pairs(result)


def split_system_rest(contexts: list[Any]) -> tuple[list[Any], list[Any]]:
    first_non_system = 0
    for index, item in enumerate(contexts):
        if get_context_role(item) != "system":
            first_non_system = index
            break
    return contexts[:first_non_system], contexts[first_non_system:]


def ensure_first_user_message(
    system_messages: list[Any],
    truncated_contexts: list[Any],
    original_contexts: list[Any],
) -> list[Any]:
    if truncated_contexts and get_context_role(truncated_contexts[0]) == "user":
        return [*system_messages, *truncated_contexts]

    first_user = next(
        (item for item in original_contexts if get_context_role(item) == "user"),
        None,
    )
    if first_user is None:
        return [*system_messages, *truncated_contexts]
    return [*system_messages, first_user, *truncated_contexts]


def fix_context_tool_message_pairs(contexts: list[Any]) -> list[Any]:
    fixed_contexts: list[Any] = []
    pending_assistant: Any | None = None
    pending_tools: list[Any] = []

    def flush_pending_if_valid() -> None:
        nonlocal pending_assistant, pending_tools
        if pending_assistant is not None and pending_tools:
            fixed_contexts.append(pending_assistant)
            fixed_contexts.extend(pending_tools)
        pending_assistant = None
        pending_tools = []

    for item in contexts:
        role = get_context_role(item)
        if role == "tool":
            if pending_assistant is not None:
                pending_tools.append(item)
            continue

        if role == "assistant" and has_context_tool_calls(item):
            flush_pending_if_valid()
            pending_assistant = item
            continue

        flush_pending_if_valid()
        fixed_contexts.append(item)

    flush_pending_if_valid()
    return fixed_contexts


def has_context_tool_calls(item: Any) -> bool:
    tool_calls = get_context_tool_calls(item)
    return isinstance(tool_calls, list) and len(tool_calls) > 0


def get_context_config(context: Any, event: Any) -> Any:
    get_config = getattr(context, "get_config", None)
    if not callable(get_config):
        return None

    umo = getattr(event, "unified_msg_origin", None)
    if umo:
        try:
            return get_config(umo=umo)
        except TypeError:
            pass
        except Exception:  # noqa: BLE001
            return None

    try:
        return get_config()
    except Exception:  # noqa: BLE001
        return None


def get_config_value(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, dict):
        return source.get(key, default)

    getter = getattr(source, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                value = getter(key)
            except Exception:  # noqa: BLE001
                return default
            return default if value is None else value
        except Exception:  # noqa: BLE001
            return default

    return getattr(source, key, default)


def build_compression_prompt(
    *,
    current_message_info: str,
    main_history: str,
    group_context: str,
) -> str:
    return (
        "你是 AstrNa 群聊上下文筛选器。你的任务不是回复用户，而是从给定上下文里"
        "找出和本次需要回复的消息相关的群聊内容，并梳理清楚群聊发言之间的关系。\n\n"
        "严格要求：\n"
        "1. 不要生成给用户的回复，不要给出回复建议。\n"
        "2. 请优先关注群聊滚动窗口里最近 10-20 条消息，但必须完整阅读全部群聊上下文，再综合判断哪些内容和当前待回复消息相关，不要只局限在最近 10-20 条。\n"
        "3. 必须把“当前触发者”和“历史相关消息的发送者/话题源头”分开。当前触发者才是本轮需要回复的人，不能因为某个历史话题由别人发起，就把当前消息误判成那个人发的。\n"
        "4. 相关内容请尽量保留原文、发言人和时间；拿不准时可以多筛几条。\n"
        "5. 每条相关原文都要尽量写清楚：是谁发的、这句话是在回复谁/引用谁/接谁的话、和当前待回复消息有什么关系。\n"
        "6. 如果记录里出现 Quote、At、DIRECTED AT YOU 等标记，请结合这些标记解释回复对象或引用关系。\n"
        "7. 简短摘要必须讲清楚当前群友在群里主要聊的话题是什么，包括最近这段群聊围绕哪些主题展开、话题是否发生转移、哪些人围绕哪个话题发言。\n"
        "8. 如果没有明显相关原文，也要说明没有找到明显相关原文，但仍要总结当前群友正在聊的话题。\n"
        "9. 输出必须使用下面三个小节标题：相关原文摘录、简短摘要、说明。\n"
        "10. 相关原文摘录中必须写明：当前触发者是谁；每条相关历史消息是谁发的；当前消息是在承接谁的话题，或没有明确承接关系。\n"
        "11. 如果无法判断当前消息承接谁的话题，请明确写“不确定承接对象”，不要猜成某个群友。\n"
        "12. 说明小节必须写明：这里只是上下文筛选，不是回复建议。\n"
        "13. 主历史中的 <system_reminder>、AstrNa identity metadata 和身份 JSON 是身份资料，不是用户实际发言。\n"
        "14. 相关原文只摘聊天正文，不摘身份卡。\n"
        "15. 昵称、用户 ID、时间、引用对象：有可靠记录才保留，缺失就写未知，不得猜测。\n"
        "16. 原生滚动记录可能只有昵称，没有 QQ 号：不得根据同名昵称、管理员名单或当前触发者补号。\n"
        "17. 不同用户 ID 即使同昵称，也必须视为不同人。\n"
        "18. 同一用户 ID 的昵称变化，可以用于理解人物关系。\n"
        "19. 身份卡只解释它所属的那条消息，不能套给相邻发言人。\n"
        "20. 历史身份按快照表述：例如写“该条记录中标注为管理员”，不要当成当前实时身份。\n"
        "21. 生日、群角色、管理员、真实昵称等身份事实按相关性用自然语言补充：与当前话题或人物关系有关时保留，不相关时省略；生日和管理权限同时相关时可以都写。\n"
        "22. 不复制完整身份 JSON，不重复整份群主/管理员名单。\n"
        "23. 用户正常讨论 JSON、代码或配置时，那些仍属于聊天正文，可以摘录。\n\n"
        "当前触发消息身份与内容：\n"
        f"{current_message_info}\n\n"
        "主会话最近历史（已按 AstrBot 当前上下文轮次设置预裁剪）：\n"
        f"{main_history}\n\n"
        "AstrBot 最近群聊滚动窗口（记录条数沿用 AstrBot 当前群聊上下文设置）：\n"
        f"{group_context}\n\n"
        "请只输出：\n"
        "相关原文摘录：\n"
        "- 当前触发者：...\n"
        "- 原文：...\n"
        "  关系：谁发的；在回复谁/引用谁/接谁的话。\n"
        "  相关原因：这条消息为什么和当前待回复消息有关。\n\n"
        "简短摘要：\n"
        "当前群友主要在聊：...\n"
        "话题脉络：...\n\n"
        "说明：\n"
        "这里只是上下文筛选，不是回复建议。"
    )


IDENTITY_METADATA_PREFIX = "AstrNa identity metadata:"
IDENTITY_ECHO_TAG_PATTERN = re.compile(
    r"<\s*/?\s*system_reminder\b[^>]*>",
    re.IGNORECASE,
)


def extract_astrna_identity_texts(contexts: Any) -> list[str]:
    """沿小模型实际可见文本提取全部身份卡，覆盖旧版工具字符串与多条追问。"""
    return re.findall(
        rf"{re.escape(IDENTITY_METADATA_PREFIX)}\s*(.*?)\s*</system_reminder>",
        format_contexts(contexts),
        flags=re.DOTALL,
    )


def contains_identity_card_echo(
    text: str,
    known_identity_texts: list[str] | None = None,
) -> bool:
    """检查小模型原始输出是否原样复制身份卡：标签、前缀或整卡 JSON。"""
    normalized = str(text or "")
    if IDENTITY_ECHO_TAG_PATTERN.search(normalized):
        return True
    if IDENTITY_METADATA_PREFIX in normalized:
        return True
    known_cards = []
    for identity_text in known_identity_texts or []:
        if identity_text and identity_text in normalized:
            return True
        try:
            card = json.loads(identity_text)
        except json.JSONDecodeError:
            continue
        if isinstance(card, dict) and card:
            known_cards.append(card)
    if known_cards:
        # 只比对输入中已有的完整身份对象，允许重新排版，普通配置 JSON 保持可用。
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", normalized):
            try:
                card, _ = decoder.raw_decode(normalized, match.start())
            except json.JSONDecodeError:
                continue
            if card in known_cards:
                return True
    return False


def is_valid_compression_output(
    text: str,
    *,
    known_identity_texts: list[str] | None = None,
) -> bool:
    normalized = str(text or "").strip()
    if not normalized:
        return False
    if not all(marker in normalized for marker in OUTPUT_REQUIRED_MARKERS):
        return False
    if not any(marker in normalized for marker in OUTPUT_DISCLAIMER_MARKERS):
        return False
    if REPLY_SUGGESTION_PATTERN.search(normalized):
        return False
    if contains_identity_card_echo(normalized, known_identity_texts):
        return False
    return True


def build_injected_context_text(
    compressed_text: str,
    *,
    current_identity: CurrentMessageIdentity,
) -> str:
    text = str(compressed_text or "").strip()
    return (
        "<system_reminder>\n"
        f"{ASTRNA_GROUP_CONTEXT_TITLE}：\n"
        f"{format_current_message_identity(current_identity)}\n\n"
        "以下内容来自当前群聊聊天内容中与本次回复相关的消息，已经由压缩模型筛选。"
        "请优先相信上面的当前触发者信息；不要把筛选出的历史话题发起人误当成本轮发言人。"
        "这里只是上下文筛选，不是回复建议。\n\n"
        f"{text}\n"
        "</system_reminder>"
    )


def build_fallback_context_text(
    records: list[str],
    *,
    current_identity: CurrentMessageIdentity,
) -> str:
    recent_count = len(records)
    joined_records = "\n".join(records)
    return (
        "<system_reminder>\n"
        f"{ASTRNA_GROUP_CONTEXT_FALLBACK_TITLE}：\n"
        f"{format_current_message_identity(current_identity)}\n\n"
        f"以下是当前群聊最近的 {recent_count} 条消息，作为压缩模型筛选之外的兜底上下文。"
        "这些内容只是群聊事实背景，不是回复建议；请结合当前用户消息自行判断相关性。"
        "不要把下面历史消息的发送者误当成本轮当前触发者。\n"
        "--- BEGIN RECENT GROUP MESSAGES ---\n"
        f"{joined_records}\n"
        "--- END RECENT GROUP MESSAGES ---\n"
        "</system_reminder>"
    )


def normalize_provider_id(value: Any) -> str:
    return str(value or "").strip()


def load_group_chat_context_cls() -> type | None:
    try:
        from astrbot.builtin_stars.astrbot.group_chat_context import GroupChatContext
    except Exception:
        return None
    return GroupChatContext
