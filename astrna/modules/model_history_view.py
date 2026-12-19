from __future__ import annotations

from contextlib import aclosing
from dataclasses import dataclass
from functools import wraps
from weakref import ref
from typing import Any, Callable

from ..utils.patching import (
    is_wrapper_active,
    mark_wrapper_active,
    mark_wrapper_inactive,
    same_callable,
    unwrap_inactive_wrapper,
)
from .image_history_context import sanitize_messages as sanitize_image_messages
from .tool_history_context import sanitize_messages as sanitize_tool_messages


_RUNNER_VIEW_STATE = "_astrna_model_history_view_state"


@dataclass(eq=False)
class RunnerHistoryViewState:
    history_refs: dict[int, tuple[int, Callable[[], Any]]]
    anchor: Any
    group_state: Any = None


class ModelHistoryViewModule:
    """在事件宿主的模型出站边界处理可证明属于旧回合的副本。"""

    _runner_cls: type | None = None
    _original_reset: Any = None
    _reset_wrapper: Any = None
    _original_recorded: Any = None
    _recorded_wrapper: Any = None
    _original_requery: Any = None
    _requery_wrapper: Any = None
    _original_legacy_sanitize: Any = None
    _legacy_sanitize_wrapper: Any = None
    _active_module: ModelHistoryViewModule | None = None

    def __init__(self, logger: Any, config: Callable[[], dict[str, Any]]):
        self.logger = logger
        self.config = config
        self._installed = False

    @staticmethod
    def _load_runner_cls() -> type | None:
        try:
            from astrbot.core.agent.runners.tool_loop_agent_runner import (
                ToolLoopAgentRunner,
            )
        except ImportError:
            return None
        return ToolLoopAgentRunner

    @classmethod
    def available(cls) -> bool:
        return cls._active_module is not None and cls._recorded_wrapper is not None

    @classmethod
    def host_supports_view(cls) -> bool:
        return callable(getattr(cls._load_runner_cls(), "_recorded_responses", None))

    @staticmethod
    def state_for_runner(runner: Any) -> RunnerHistoryViewState | None:
        return getattr(runner, _RUNNER_VIEW_STATE, None)

    @classmethod
    def can_project(cls, runner: Any) -> bool:
        return cls.available() and cls.state_for_runner(runner) is not None

    def install(self) -> bool:
        cls = type(self)
        if self._installed and cls._active_module is self:
            return True
        runner_cls = self._load_runner_cls()
        if runner_cls is None:
            return False
        if cls._active_module is not None and cls._active_module is not self:
            cls._active_module.terminate()
        if cls._runner_cls is not None and cls._runner_cls is not runner_cls:
            cls.restore_patch()
        original_reset = unwrap_inactive_wrapper(getattr(runner_cls, "reset", None))
        original_recorded = unwrap_inactive_wrapper(
            getattr(runner_cls, "_recorded_responses", None)
        )
        if not callable(original_reset):
            return False
        event_host = callable(original_recorded)

        @wraps(original_reset, updated=())
        async def reset(runner: Any, *args: Any, **kwargs: Any) -> Any:
            active = cls._active_module is self and is_wrapper_active(reset)
            request = kwargs.get("request", args[1] if len(args) > 1 else None)
            history = getattr(request, "contexts", None)
            history_count = len(history) if isinstance(history, list) else None
            system_count = int(bool(getattr(request, "system_prompt", None)))
            creates_user = (
                getattr(request, "prompt", None) is not None
                or bool(getattr(request, "image_urls", None))
                or bool(getattr(request, "audio_urls", None))
                or bool(getattr(request, "extra_user_content_parts", None))
            )
            if active:
                setattr(runner, _RUNNER_VIEW_STATE, None)
            result = await original_reset(runner, *args, **kwargs)
            if active and cls._active_module is self and is_wrapper_active(reset) and creates_user:
                try:
                    self.capture_runner(runner, request, history_count, system_count)
                except Exception as exc:  # noqa: BLE001
                    self._log("debug", "AstrNa 登记模型历史视图边界失败: %s", exc)
            return result

        async def recorded(
            runner: Any, payload: dict[str, Any], *, contexts: list[Any], streaming: bool,
        ):
            active = cls._active_module is self and is_wrapper_active(recorded)
            projected = contexts
            if active:
                try:
                    projected = self.project(runner, contexts)
                    projected = self.clean_proven_deepseek_history(runner, projected, payload)
                except Exception as exc:  # noqa: BLE001
                    self._log("debug", "AstrNa 构造模型历史视图失败，保留原输入: %s", exc)
                    projected = contexts
            async with aclosing(original_recorded(
                runner, payload, contexts=projected, streaming=streaming,
            )) as responses:
                async for response in responses:
                    yield response

        original_requery = unwrap_inactive_wrapper(
            getattr(runner_cls, "_build_tool_requery_context", None)
        )
        if callable(original_requery):
            def requery(runner: Any, *args: Any, **kwargs: Any) -> Any:
                result = original_requery(runner, *args, **kwargs)
                if cls._active_module is not self or not is_wrapper_active(requery):
                    return result
                messages = getattr(getattr(runner, "run_context", None), "messages", None)
                if not isinstance(messages, list) or not isinstance(result, list) or len(result) != len(messages) + 1:
                    return result
                try:
                    model = getattr(getattr(runner, "req", None), "model", None)
                    cleaned = self.clean_proven_deepseek_history(runner, messages, {"model": model})
                    kept = {id(message) for message in cleaned} if cleaned is not messages else None
                    projected = self.project(runner, messages) if event_host else messages
                    if projected is messages and kept is None:
                        return result
                    outgoing = []
                    for index, (source, replacement) in enumerate(zip(messages, projected, strict=True)):
                        drop = kept is not None and id(source) not in kept
                        if (drop or source is not replacement) and (
                            not hasattr(source, "model_dump") or source.model_dump() != result[index]
                        ):
                            return result
                        if not drop:
                            outgoing.append(result[index] if source is replacement else replacement.model_dump())
                    outgoing.append(result[-1])
                    return outgoing
                except Exception as exc:  # noqa: BLE001
                    self._log("debug", "AstrNa 工具重查视图回退: %s", exc)
                    return result

            cls._original_requery = original_requery
            cls._requery_wrapper = requery
            mark_wrapper_active(requery, original_requery)
            runner_cls._build_tool_requery_context = requery

        original_legacy_sanitize = unwrap_inactive_wrapper(
            getattr(runner_cls, "_sanitize_contexts_for_provider", None)
        )
        if not event_host and callable(original_legacy_sanitize):
            def legacy_sanitize(runner: Any, contexts: list[Any]) -> Any:
                if cls._active_module is self and is_wrapper_active(legacy_sanitize):
                    try:
                        model = getattr(getattr(runner, "req", None), "model", None)
                        contexts = self.clean_proven_deepseek_history(
                            runner, contexts, {"model": model}, require_provider_default=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._log("debug", "AstrNa 旧宿主 DeepSeek 历史视图回退: %s", exc)
                return original_legacy_sanitize(runner, contexts)

            cls._original_legacy_sanitize = original_legacy_sanitize
            cls._legacy_sanitize_wrapper = legacy_sanitize
            mark_wrapper_active(legacy_sanitize, original_legacy_sanitize)
            runner_cls._sanitize_contexts_for_provider = legacy_sanitize

        cls._runner_cls = runner_cls
        cls._original_reset = original_reset
        cls._reset_wrapper = reset
        cls._original_recorded = original_recorded
        mark_wrapper_active(reset, original_reset)
        runner_cls.reset = reset
        if event_host:
            cls._recorded_wrapper = recorded
            mark_wrapper_active(recorded, original_recorded)
            runner_cls._recorded_responses = recorded
        cls._active_module = self
        self._installed = True
        return True

    def capture_runner(
        self, runner: Any, request: Any, history_count: int | None, system_count: int,
    ) -> None:
        if history_count is None:
            return
        messages = getattr(getattr(runner, "run_context", None), "messages", None)
        history_end = system_count + history_count
        if not isinstance(messages, list) or len(messages) != history_end + 1:
            return
        anchor = messages[history_end]
        if getattr(anchor, "role", None) != "user" or getattr(anchor, "_no_save", False):
            return
        history_refs = {}
        for index, message in enumerate(messages[system_count:history_end]):
            try:
                reference = ref(message)
            except TypeError:
                reference = lambda message=message: message  # noqa: E731
            history_refs[id(message)] = (index, reference)
        pending = getattr(request, "_astrna_image_history_caption_pending", None)
        if pending is not None and anchor is not None:
            setattr(pending, "target_message", anchor)

        group_state = None
        try:
            from .group_chat_context_handoff import GroupChatContextHandoffModule

            handoff = GroupChatContextHandoffModule._active_module
            if handoff is not None:
                group_state = handoff._find_runner_request(runner)
        except (ImportError, AttributeError):
            group_state = None
        setattr(
            runner,
            _RUNNER_VIEW_STATE,
            RunnerHistoryViewState(history_refs, anchor, group_state),
        )

    def clean_proven_deepseek_history(
        self, runner: Any, contexts: list[Any], payload: dict[str, Any], *,
        require_provider_default: bool = False,
    ) -> list[Any]:
        if not self.config().get("fix_deepseek_v4_400", False):
            return contexts
        from .deepseek_v4_400 import DeepSeekV4400Module, should_fix_deepseek_v4_payload

        module = DeepSeekV4400Module._active_module
        state = self.state_for_runner(runner)
        provider = getattr(runner, "provider", None)
        provider_cls = DeepSeekV4400Module._provider_cls
        if module is None or state is None or provider_cls is None or not isinstance(provider, provider_cls):
            return contexts
        default_model = provider.get_model()
        if require_provider_default and not should_fix_deepseek_v4_payload(provider, {"model": default_model}):
            return contexts
        if not should_fix_deepseek_v4_payload(provider, {
            "model": payload.get("model") or default_model,
        }):
            return contexts
        anchor = next((i for i, message in enumerate(contexts) if message is state.anchor), None)
        if anchor is None:
            return contexts
        removed = set()
        for index, message in enumerate(contexts[:anchor]):
            known = state.history_refs.get(id(message))
            if known is None or known[1]() is not message:
                continue
            if getattr(message, "role", None) != "assistant" or getattr(message, "_no_save", False):
                continue
            dump = getattr(message, "model_dump", None)
            if callable(dump) and module.clean_contexts([dump()]).removed_count:
                removed.add(index)
        return [message for index, message in enumerate(contexts) if index not in removed] if removed else contexts

    def project(self, runner: Any, contexts: list[Any]) -> list[Any]:
        config = self.config()
        tool_enabled = bool(config.get("optimize_tool_history_context", False))
        image_enabled = bool(config.get("optimize_image_history_context", False))
        group_enabled = bool(config.get("optimize_group_chat_context", False))
        if not (tool_enabled or image_enabled or group_enabled):
            return contexts
        state = self.state_for_runner(runner)
        if state is None:
            return contexts
        boundary = next(
            (index for index, message in enumerate(contexts) if message is state.anchor),
            None,
        ) if state.anchor is not None else None
        if boundary is None:
            return contexts
        prefix = contexts[:boundary]
        suffix = contexts[boundary:]
        changed = False
        start = 0
        last = -2
        for end in range(boundary + 1):
            message = prefix[end] if end < boundary else None
            known = state.history_refs.get(id(message))
            index = known[0] if known is not None and known[1]() is message else None
            if index is None or index != last + 1:
                if start < end:
                    segment = prefix[start:end]
                    if tool_enabled:
                        segment, tool_changed = sanitize_tool_messages(segment)
                        changed = changed or tool_changed
                    if image_enabled:
                        segment, image_changed = sanitize_image_messages(segment)
                        changed = changed or image_changed
                    prefix[start:end] = segment
                start = end if index is not None else end + 1
            last = index if index is not None else -2
        if group_enabled and suffix and suffix[0] is state.anchor and state.group_state is not None:
            part = state.group_state.frozen_part
            if part is not None and state.group_state.channel.active:
                from .group_chat_context_handoff import _load_text_part_cls
                from .group_chat_context_optimizer import mark_part_as_temp
                from .image_history_context import append_caption_summary, clone_message

                text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                if not isinstance(text, str):
                    return contexts
                anchor = suffix[0]
                if isinstance(getattr(anchor, "content", None), str):
                    text_part_cls = _load_text_part_cls()
                    if text_part_cls is not None:
                        suffix[0] = clone_message(
                            anchor,
                            content=[text_part_cls(text=anchor.content)],
                        )
                suffix, group_changed = append_caption_summary(suffix, 0, text)
                if group_changed:
                    mark_part_as_temp(suffix[0].content[-1])
                changed = changed or group_changed
        return [*prefix, *suffix] if changed else contexts

    def terminate(self) -> None:
        cls = type(self)
        if cls._active_module is self:
            cls.restore_patch()
        self._installed = False

    @classmethod
    def restore_patch(cls) -> None:
        for method, wrapper_attr, original_attr in (
            ("reset", "_reset_wrapper", "_original_reset"),
            ("_recorded_responses", "_recorded_wrapper", "_original_recorded"),
            ("_build_tool_requery_context", "_requery_wrapper", "_original_requery"),
            ("_sanitize_contexts_for_provider", "_legacy_sanitize_wrapper", "_original_legacy_sanitize"),
        ):
            wrapper = getattr(cls, wrapper_attr)
            original = getattr(cls, original_attr)
            mark_wrapper_inactive(wrapper)
            if cls._runner_cls is not None and original is not None:
                current = getattr(cls._runner_cls, method, None)
                if same_callable(current, wrapper):
                    setattr(cls._runner_cls, method, unwrap_inactive_wrapper(original))
            setattr(cls, wrapper_attr, None)
            setattr(cls, original_attr, None)
        cls._runner_cls = None
        cls._active_module = None

    def _log(self, level: str, *args: Any) -> None:
        log = getattr(self.logger, level, None)
        if callable(log):
            log(*args)
