"""AstrBot 内置及运行时工具来源与资源设置的兼容探测。"""

from __future__ import annotations

import inspect
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from .host_compat import load_module


_RUNTIME_TOOL_MODULES = (
    "astrbot.core.astr_agent_runtime.tools.computer_tools",
    "astrbot.core.astr_agent_runtime.tools.web_search_tools",
    "astrbot.core.astr_agent_runtime.tools.knowledge_base_tools",
    "astrbot.core.astr_agent_runtime.tools.message_tools",
    "astrbot.core.astr_agent_runtime.tools.cron_tools",
    "astrbot.core.astr_agent_runtime.tools.subagent",
)
_RUNTIME_MODULE_PREFIX = "astrbot.core.astr_agent_runtime.tools."


@lru_cache(maxsize=1)
def _runtime_tool_classes() -> tuple[type, ...]:
    try:
        from astrbot.core.agent.tool import FunctionTool
    except Exception:  # noqa: BLE001
        return ()

    classes: dict[tuple[str, str], type] = {}
    for module_path in _RUNTIME_TOOL_MODULES:
        module = load_module(module_path)
        if module is None:
            continue
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and value is not FunctionTool
                and issubclass(value, FunctionTool)
                and value.__module__.startswith(_RUNTIME_MODULE_PREFIX)
            ):
                classes[(value.__module__, value.__qualname__)] = value
    return tuple(
        classes[key]
        for key in sorted(classes)
    )


@lru_cache(maxsize=1)
def _runtime_tool_templates() -> tuple[Any, ...]:
    tools: dict[str, Any] = {}
    for tool_cls in _runtime_tool_classes():
        try:
            tool = tool_cls()
        except Exception:  # noqa: BLE001
            continue
        name = getattr(tool, "name", None)
        if isinstance(name, str) and name and name not in tools:
            tools[name] = tool
    return tuple(tools.values())


def iter_host_builtin_tools(manager: Any) -> list[Any]:
    """旧版读注册表；beta2 从主 Agent 实际使用的工具模块生成只读模板。"""
    iterator = getattr(manager, "iter_builtin_tools", None)
    if callable(iterator):
        try:
            tools = iterator()
        except Exception:  # noqa: BLE001
            return []
        return list(tools) if isinstance(tools, list) else []
    return list(_runtime_tool_templates())


def is_host_runtime_tool(tool: Any) -> bool:
    """只探测宿主精确类；调用方须先排除插件登记和权限代理。"""
    return type(tool) in _runtime_tool_classes()


_TOOL_SETTINGS_SCOPE = "global_resource_settings"
_prefetched_tool_settings: ContextVar[dict[tuple[str, str, str], Any] | None] = (
    ContextVar("astrna_tool_settings", default=None)
)


def tool_resource_key(tool: Any) -> str | None:
    resource_key = getattr(getattr(tool, "resource_ref", None), "key", None)
    if isinstance(resource_key, str) and resource_key:
        return resource_key
    try:
        from astrbot.core.resource_settings import tool_ref  # type: ignore

        resource_key = tool_ref(tool).key
    except Exception:  # noqa: BLE001 - 旧宿主没有资源级身份
        return None
    return resource_key if isinstance(resource_key, str) and resource_key else None


def read_tool_setting(
    key: str,
    default: Any,
    *,
    scope: str,
    scope_id: str,
) -> Any:
    prefetched = _prefetched_tool_settings.get()
    if prefetched is not None:
        value = prefetched.get((scope, scope_id, key), default)
        return default if value is None else value
    from astrbot.core import sp  # type: ignore

    return sp.get(key, default, scope=scope, scope_id=scope_id)


async def prefetch_tool_settings() -> Any:
    """在异步控制台入口预取资源设置，同步构建函数随后复用本任务快照。"""
    try:
        from astrbot.core import sp  # type: ignore

        values: dict[tuple[str, str, str], Any] = {}
        rows = await sp.range_get_async(_TOOL_SETTINGS_SCOPE, "global")
        for row in rows:
            value = getattr(row, "value", {})
            if isinstance(value, dict) and "val" in value:
                values[(_TOOL_SETTINGS_SCOPE, "global", row.key)] = value["val"]
        for key in ("tool_permissions", "inactivated_llm_tools"):
            legacy = await sp.get_async(_TOOL_SETTINGS_SCOPE, "legacy", key, None)
            values[(_TOOL_SETTINGS_SCOPE, "legacy", key)] = legacy
            if legacy is not None:
                continue
            old = sp.global_get(key, None)
            if inspect.isawaitable(old):
                old = await old
            values[("global", "global", key)] = old
        return _prefetched_tool_settings.set(values)
    except Exception:  # noqa: BLE001 - 旧宿主或读取失败时保留同步降级
        return _prefetched_tool_settings.set(None)


def reset_tool_settings(token: Any) -> None:
    _prefetched_tool_settings.reset(token)
