from __future__ import annotations

import asyncio
import weakref
from typing import Any

from .modules.auto_cache_cleanup import AutoCacheCleanupModule
from .modules.builtin_command_allowlist import BuiltinCommandAllowlistModule
from .modules.deepseek_v4_400 import DeepSeekV4400Module
from .modules.dynamic_system_prompt import DynamicSystemPromptModule
from .modules.forward_nodes import (
    FORWARD_NODE_HARD_LIMIT_DEFAULT,
    FORWARD_NODE_MAX_LENGTH_DEFAULT,
    ForwardNodesModule,
)
from .modules.image_caption import ImageCaptionModule
from .modules.image_history_context import ImageHistoryContextModule
from .modules.group_identity_tools import GroupIdentityToolsModule
from .modules.group_chat_context_optimizer import GroupChatContextOptimizerModule
from .modules.dashboard_settings import SETTING_KEYS as _DASHBOARD_SETTING_KEY_TUPLE
from .modules.group_sender_concurrency import GroupSenderConcurrencyModule
from .modules.group_sender_concurrency_session import (
    GroupSenderConcurrencySessionModule,
)
from .modules.gemini_request_headers import GeminiRequestHeadersModule
from .modules.group_wake_suppression import GroupWakeSuppressionModule
from .modules.identity_follow_up import IdentityFollowUpModule
from .modules.identity_metadata import IdentityMetadataModule
from .modules.issue_assistant import IssueAssistantModule
from .modules.long_reply_context import LongReplyContextModule
from .modules.model_history_view import ModelHistoryViewModule
from .modules.output_length_limiter import (
    DEFAULT_OUTPUT_LENGTH_LIMIT,
    OutputLengthLimiterModule,
    normalize_whitelist_umo_items,
)
from .modules.parallel_tool_use import ParallelToolUseModule
from .modules.provider_session_headers import ProviderSessionHeadersModule
from .modules.quoted_bot_media import QuotedBotMediaModule
from .modules.quoted_image_input import QuotedImageInputModule
from .modules.reply_target_history import ReplyTargetHistoryModule
from .modules.send_message_to_user import SendMessageToUserModule
from .modules.tool_call_preamble import ToolCallPreambleModule
from .modules.tool_history_context import ToolHistoryContextModule


DEFAULT_CONFIG = {
    "fix_deepseek_v4_400": False,
    "optimize_identity_metadata": False,
    "account_nickname_display": False,
    "account_nickname_only": False,
    "group_member_identity_display": False,
    "birthday_info_display": False,
    "optimize_forward_nodes": False,
    "forward_node_max_length": FORWARD_NODE_MAX_LENGTH_DEFAULT,
    "forward_node_hard_limit": FORWARD_NODE_HARD_LIMIT_DEFAULT,
    "optimize_dynamic_system_prompt": False,
    "optimize_image_history_context": False,
    "image_history_caption_enabled": False,
    "image_history_caption_provider_id": "",
    "optimize_tool_history_context": False,
    "optimize_quoted_image_input": False,
    "optimize_group_chat_context": False,
    "group_chat_context_compress_provider_id": "",
    "optimize_image_caption": False,
    "optimize_send_message_to_user": False,
    "output_length_limit_enabled": False,
    "output_length_limit_whitelist_umos": [],
    "output_length_limit_max_chars": DEFAULT_OUTPUT_LENGTH_LIMIT,
    "output_length_limit_provider_id": "",
    "output_length_limit_persona_id": "",
    "hide_tool_call_preamble": False,
    "hide_tool_call_preamble_all_groups": False,
    "hide_tool_call_preamble_all_private": False,
    "hide_tool_call_preamble_umos": [],
    "provide_group_identity_tools": False,
    "parallel_tool_use_enabled": False,
    "parallel_tool_use_allowlist": [],
    "provider_session_headers_enabled": False,
    "provider_session_headers_user_agent": True,
    "provider_session_headers_extra_name": "",
    "optimize_reply_target_history": False,
    "reply_target_media_enhance": False,
    "disable_group_at_bot_wake": False,
    "disable_group_at_bot_wake_all_groups": False,
    "disable_group_at_bot_wake_group_ids": [],
    "disable_group_reply_to_bot_wake": False,
    "disable_group_reply_to_bot_wake_all_groups": False,
    "disable_group_reply_to_bot_wake_group_ids": [],
    "optimize_long_reply_context": False,
    "unlock_group_sender_concurrency": False,
    "issue_assistant_enabled": False,
    "issue_assistant_devkit_enabled": False,
    "issue_assistant_github_token": "",
    "issue_assistant_target_umo": "",
    "auto_cleanup_astrbot_cache": False,
    "custom_builtin_commands_enabled": False,
    "custom_builtin_commands_allowlist": [],
}

# Dashboard 允许编辑的子配置严格白名单（注册表见 dashboard_settings）。
DASHBOARD_SETTING_KEYS = frozenset(_DASHBOARD_SETTING_KEY_TUPLE)

_FORWARD_LENGTH_SETTING_KEYS = frozenset(
    {"forward_node_max_length", "forward_node_hard_limit"}
)
_OUTPUT_LENGTH_SETTING_KEYS = frozenset(
    {
        "output_length_limit_whitelist_umos",
        "output_length_limit_max_chars",
        "output_length_limit_provider_id",
        "output_length_limit_persona_id",
    }
)
_WAKING_SETTING_KEYS = frozenset(
    {
        "disable_group_at_bot_wake_all_groups",
        "disable_group_at_bot_wake_group_ids",
        "disable_group_reply_to_bot_wake_all_groups",
        "disable_group_reply_to_bot_wake_group_ids",
        "custom_builtin_commands_allowlist",
    }
)
_ISSUE_ASSISTANT_SETTING_KEYS = frozenset(
    {
        "issue_assistant_devkit_enabled",
        "issue_assistant_github_token",
        "issue_assistant_target_umo",
    }
)
_PARALLEL_TOOL_SETTING_KEYS = frozenset({"parallel_tool_use_allowlist"})
_PROVIDER_SESSION_HEADER_SETTING_KEYS = frozenset(
    {
        "provider_session_headers_user_agent",
        "provider_session_headers_extra_name",
    }
)
_TOOL_CALL_PREAMBLE_SETTING_KEYS = frozenset(
    {
        "hide_tool_call_preamble_all_groups",
        "hide_tool_call_preamble_all_private",
        "hide_tool_call_preamble_umos",
    }
)
_REPLY_TARGET_SETTING_KEYS = frozenset({"reply_target_media_enhance"})


class AstrNaRuntime:
    """按配置调度 AstrNa 的运行时优化模块。"""

    def __init__(
        self,
        context: Any,
        config: dict | None,
        logger: Any,
        kv_store: Any | None = None,
        plugin_version: str = "unknown",
    ):
        self.context = context
        _migrate_output_length_whitelist_config(config)
        self.config = merge_config(config)
        self.logger = logger
        self._closed = False
        self._lifecycle_token = object()
        # 每个 Runtime 使用独立令牌，避免旧实例或并发事件误释放当前实例的计数。
        self._request_activity_owner_token = object()
        self._request_activity_events: dict[int, tuple[object, Any]] = {}
        self.deepseek_v4_400 = DeepSeekV4400Module(logger=logger)
        self.identity_metadata = IdentityMetadataModule(logger=logger)
        self.identity_follow_up = IdentityFollowUpModule(
            logger=logger,
            context=context,
            identity_metadata=self.identity_metadata,
        )
        self.forward_nodes = ForwardNodesModule(
            logger=logger,
            target_length=self.config["forward_node_max_length"],
            hard_limit=self.config["forward_node_hard_limit"],
        )
        self.dynamic_system_prompt = DynamicSystemPromptModule(
            logger=logger,
            kv_store=kv_store,
        )
        self.image_history_context = ImageHistoryContextModule(logger=logger)
        self.tool_history_context = ToolHistoryContextModule(logger=logger)
        self.quoted_image_input = QuotedImageInputModule(logger=logger)
        self.quoted_bot_media = QuotedBotMediaModule(
            logger=logger,
            kv_store=kv_store,
            context=context,
        )
        self.image_caption = ImageCaptionModule(logger=logger)
        self.send_message_to_user = SendMessageToUserModule(logger=logger)
        self.output_length_limiter = OutputLengthLimiterModule(
            context=context,
            logger=logger,
            whitelist_umos=self.config.get("output_length_limit_whitelist_umos", []),
            max_chars=self.config.get(
                "output_length_limit_max_chars",
                DEFAULT_OUTPUT_LENGTH_LIMIT,
            ),
            provider_id=self.config.get("output_length_limit_provider_id", ""),
            persona_id=self.config.get("output_length_limit_persona_id", ""),
            request_activity_end_callback=self.end_request_activity,
        )
        self.group_identity_tools = GroupIdentityToolsModule(
            context=context,
            logger=logger,
        )
        self.tool_call_preamble = ToolCallPreambleModule(
            logger=logger,
            all_groups=self.config.get("hide_tool_call_preamble_all_groups", False),
            all_private=self.config.get("hide_tool_call_preamble_all_private", False),
            umos=self.config.get("hide_tool_call_preamble_umos", []),
        )
        self.parallel_tool_use = ParallelToolUseModule(
            context=context,
            logger=logger,
            allowlist=self.config.get("parallel_tool_use_allowlist", []),
        )
        self.group_sender_concurrency = GroupSenderConcurrencyModule(logger=logger)
        self.group_sender_concurrency_session = GroupSenderConcurrencySessionModule(
            logger=logger
        )
        self.gemini_request_headers = GeminiRequestHeadersModule(logger=logger)
        self.provider_session_headers = ProviderSessionHeadersModule(
            logger=logger,
            plugin_version=plugin_version,
            extra_header_name=self.config.get("provider_session_headers_extra_name", ""),
            replace_user_agent=self.config.get(
                "provider_session_headers_user_agent", True
            ),
        )
        self.long_reply_context = LongReplyContextModule(logger=logger)
        self.group_chat_context_optimizer = GroupChatContextOptimizerModule(
            context=context,
            logger=logger,
            provider_id=self.config.get("group_chat_context_compress_provider_id", ""),
            kv_store=kv_store,
            request_activity_end_callback=self.end_request_activity,
        )
        self.model_history_view = ModelHistoryViewModule(
            logger=logger,
            config=lambda: self.config,
        )
        self.auto_cache_cleanup = AutoCacheCleanupModule(logger=logger)
        self.builtin_command_allowlist = BuiltinCommandAllowlistModule(
            logger=logger,
            enabled=self.config.get("custom_builtin_commands_enabled", False),
            allowlist=self.config.get("custom_builtin_commands_allowlist", []),
        )
        self.group_wake_suppression = GroupWakeSuppressionModule(
            logger=logger,
            disable_at_bot_wake=self.config.get("disable_group_at_bot_wake", False),
            disable_at_bot_wake_all_groups=self.config.get(
                "disable_group_at_bot_wake_all_groups",
                False,
            ),
            disable_at_bot_wake_group_ids=self.config.get(
                "disable_group_at_bot_wake_group_ids",
                [],
            ),
            disable_reply_to_bot_wake=self.config.get(
                "disable_group_reply_to_bot_wake",
                False,
            ),
            disable_reply_to_bot_wake_all_groups=self.config.get(
                "disable_group_reply_to_bot_wake_all_groups",
                False,
            ),
            disable_reply_to_bot_wake_group_ids=self.config.get(
                "disable_group_reply_to_bot_wake_group_ids",
                [],
            ),
        )
        self._configure_group_context_persist_callback()
        self.issue_assistant = IssueAssistantModule(
            context=context,
            logger=logger,
            kv_store=kv_store,
            enabled=self.config.get("issue_assistant_enabled", False),
            devkit_enabled=self.config.get("issue_assistant_devkit_enabled", False),
            github_token=self.config.get("issue_assistant_github_token", ""),
            target_umo=self.config.get("issue_assistant_target_umo", ""),
        )
        self.reply_target_history = ReplyTargetHistoryModule(
            logger=logger,
            kv_store=kv_store,
            semantic_enabled=self.config.get("optimize_reply_target_history", False),
        )
        if self.config.get("optimize_forward_nodes", False):
            self.forward_nodes.install()
        if self.config.get("optimize_dynamic_system_prompt", False):
            self.dynamic_system_prompt.install()
        self._sync_reply_target_history()
        self._sync_model_history_view()
        if self.config.get("optimize_image_history_context", False):
            self.image_history_context.install()
        if self.config.get("optimize_tool_history_context", False):
            self.tool_history_context.install()
        if self.config.get("fix_deepseek_v4_400", False):
            self.deepseek_v4_400.install()
        self._configure_image_caption()
        self._configure_quoted_image_input()
        self._configure_quoted_bot_media()
        if self.config.get("optimize_send_message_to_user", False):
            self.send_message_to_user.install()
        if self.config.get("output_length_limit_enabled", False):
            self.output_length_limiter.install()
        self._configure_tool_call_preamble()
        if self.config.get("provide_group_identity_tools", False):
            self.group_identity_tools.install()
        self._configure_parallel_tool_use()
        if self.config.get("optimize_long_reply_context", False):
            self.long_reply_context.install()
        if self.config.get("unlock_group_sender_concurrency", False):
            self._install_group_sender_concurrency()
        self._sync_gemini_request_headers()
        self._configure_group_chat_context_optimizer()
        self._configure_waking_check_chain()
        self._configure_auto_cache_cleanup()
        self._configure_provider_session_headers()
        self._configure_identity_follow_up()

    def update_dashboard_switch(self, key: str, value: bool) -> None:
        """同步功能控制台修改的单个布尔主开关到合并配置副本。

        只接受 DEFAULT_CONFIG 中的布尔键。唤醒检查早于模型请求，
        因此指令白名单和群聊唤醒规则必须在切换时同步。
        """
        if key not in DEFAULT_CONFIG:
            raise ValueError(f"未知的配置开关: {key}")
        if not isinstance(DEFAULT_CONFIG[key], bool) or type(value) is not bool:
            raise ValueError("仅允许修改布尔主开关")
        self.config[key] = value
        if key == "parallel_tool_use_enabled":
            self._configure_parallel_tool_use()
        elif key in (
            "custom_builtin_commands_enabled",
            "disable_group_at_bot_wake",
            "disable_group_reply_to_bot_wake",
        ):
            self._configure_waking_check_chain()
        elif key == "provider_session_headers_enabled":
            self._configure_provider_session_headers()
        elif key == "optimize_quoted_image_input":
            self._configure_quoted_image_input()
        elif key == "optimize_reply_target_history":
            self._sync_reply_target_history()
            self._configure_quoted_bot_media()
        elif key == "optimize_image_history_context":
            if self._closed:
                return
            self.image_history_context.configure_caption(
                value and self.config.get("image_history_caption_enabled", False)
            )
            self._configure_quoted_bot_media()
            self._rebuild_history_save_chain(
                image_history_enabled=value,
                tool_history_enabled=self.config.get(
                    "optimize_tool_history_context", False
                ),
                long_reply_enabled=self.config.get("optimize_long_reply_context", False),
                group_concurrency_enabled=self.config.get(
                    "unlock_group_sender_concurrency", False
                ),
            )
        elif key == "optimize_image_caption":
            self._configure_image_caption()
        elif key == "unlock_group_sender_concurrency":
            if self._closed:
                return
            if value:
                self._install_group_sender_concurrency()
            else:
                self._terminate_group_sender_concurrency()
            self._sync_gemini_request_headers()
        elif key == "optimize_group_chat_context":
            self._configure_group_chat_context_optimizer()
        elif key == "hide_tool_call_preamble":
            self._configure_tool_call_preamble()
        elif key == "optimize_identity_metadata":
            self._configure_identity_follow_up()

    def _identity_metadata_options(self) -> dict[str, bool]:
        account_nickname_display = self.config.get(
            "account_nickname_display",
            False,
        )
        return {
            "account_nickname_display": account_nickname_display,
            "account_nickname_only": (
                account_nickname_display
                and self.config.get("account_nickname_only", False)
            ),
            "group_member_identity_display": self.config.get(
                "group_member_identity_display",
                False,
            ),
            "birthday_info_display": self.config.get(
                "birthday_info_display",
                False,
            ),
        }

    def _configure_identity_follow_up(self) -> None:
        if self._closed:
            return
        enabled = bool(self.config.get("optimize_identity_metadata", False))
        self.identity_follow_up.configure(
            enabled=enabled,
            **self._identity_metadata_options(),
        )
        if enabled:
            self.identity_follow_up.install()
        else:
            self.identity_follow_up.terminate()

    def _sync_reply_target_history(self) -> None:
        if self._closed:
            return
        enabled = self.config.get("optimize_reply_target_history", False)
        was_enabled = self.reply_target_history.semantic_enabled
        self.reply_target_history.set_semantic_enabled(enabled)
        if enabled:
            self.reply_target_history.install()
        elif was_enabled:
            self.reply_target_history.terminate()

    def _sync_model_history_view(self) -> None:
        if getattr(self, "_closed", False):
            return
        enabled = any(
            self.config.get(key, False)
            for key in (
                "optimize_tool_history_context",
                "optimize_image_history_context",
                "optimize_group_chat_context",
                "fix_deepseek_v4_400",
            )
        )
        if enabled:
            self.model_history_view.install()
        else:
            self.model_history_view.terminate()

    def _configure_image_caption(self) -> None:
        if self._closed:
            return
        if self.config.get("optimize_image_caption", False):
            self.image_caption.install()
        else:
            self.image_caption.terminate()

    def _configure_quoted_image_input(self) -> None:
        if self._closed:
            return
        if self.config.get("optimize_quoted_image_input", False):
            self.quoted_image_input.install()
        else:
            self.quoted_image_input.terminate()

    def _configure_quoted_bot_media(self) -> None:
        if getattr(self, "_closed", False):
            return
        enabled = bool(
            self.config.get("optimize_reply_target_history", False)
            and self.config.get("reply_target_media_enhance", False)
        )
        if enabled:
            self.reply_target_history.set_self_quote_detector(
                self.quoted_bot_media.is_quote_from_self_async
            )
            self.quoted_bot_media.install()
        else:
            self.reply_target_history.set_self_quote_detector(None)
            if self.config.get("optimize_image_history_context", False) and self.config.get(
                "image_history_caption_enabled", False,
            ):
                self.quoted_bot_media.install(track_qq=False)
            else:
                self.quoted_bot_media.terminate()

    def _install_group_sender_concurrency(self) -> bool:
        """按宿主能力选择新版 AgentSession 后端或旧版包装后端。

        新版宿主优先使用按发送者分区的 Session 后端；旧宿主没有
        ``AgentSession`` 时退回旧包装。两个后端互斥，避免同一方法被两层
        包装争抢所有权。
        """
        if self.group_sender_concurrency_session.probe():
            self.group_sender_concurrency.terminate()
            return self.group_sender_concurrency_session.install()
        self.group_sender_concurrency_session.terminate()
        return self.group_sender_concurrency.install()

    def _terminate_group_sender_concurrency(self, *, preserve_state: bool = False) -> None:
        """卸载两个后端；preserve_state 保留在途回合与发送锁。"""
        self.group_sender_concurrency_session.terminate(
            preserve_state=preserve_state
        )
        self.group_sender_concurrency.terminate(preserve_state=preserve_state)

    def _group_sender_concurrency_installed(self) -> bool:
        """群发送者并发的真实安装状态，与用户配置开关区分。"""
        return bool(
            getattr(self.group_sender_concurrency_session, "_installed", False)
            or getattr(self.group_sender_concurrency, "_installed", False)
        )

    def group_sender_concurrency_capability(self) -> dict[str, Any]:
        """向控制台报告群聊并发的可用后端与真实安装结果。

        ``enabled`` 只代表用户配置；这里区分宿主是否具备入口（available）
        以及补丁是否真的装上（effective），避免「显示已开启但实际未生效」。
        """
        from .utils import host_compat

        session_backend = bool(self.group_sender_concurrency_session.probe())
        legacy_backend = False
        if not session_backend:
            internal = host_compat.load_class(
                "astrbot.core.pipeline.process_stage.method.agent_sub_stages.internal",
                "InternalAgentSubStage",
            )
            follow_up = host_compat.load_module(
                "astrbot.core.pipeline.process_stage.follow_up"
            )
            legacy_backend = bool(
                internal is not None
                and follow_up is not None
                and callable(getattr(internal, "_save_to_history", None))
                and callable(getattr(follow_up, "register_active_runner", None))
            )
        effective = self._group_sender_concurrency_installed()
        capability: dict[str, Any] = {
            "backend": (
                "session" if session_backend else ("legacy" if legacy_backend else "none")
            ),
            "available": bool(session_backend or legacy_backend),
            "effective": effective,
        }
        if not capability["available"]:
            capability["reason"] = "当前 AstrBot 版本没有可用的群聊并发入口"
        elif not effective and self.config.get("unlock_group_sender_concurrency", False):
            capability["reason"] = "功能已开启，但并发补丁尚未安装成功"
        return capability

    def _sync_gemini_request_headers(self) -> None:
        """让 Gemini 请求级 CID 适配跟随群并发的真实安装结果。"""
        enabled = (
            not self._closed
            and self.config.get("unlock_group_sender_concurrency", False)
            and self._group_sender_concurrency_installed()
        )
        if enabled:
            self.gemini_request_headers.install()
        else:
            self.gemini_request_headers.terminate()

    def _configure_tool_call_preamble(self) -> None:
        """按主开关热安装或卸载过场白门卫，并同步三个范围子配置。"""
        if getattr(self, "_closed", False):
            # 插件已终止：被 shield 保护的旧 Dashboard 保存任务不得重新激活。
            return
        self.tool_call_preamble.configure(
            all_groups=self.config.get("hide_tool_call_preamble_all_groups", False),
            all_private=self.config.get("hide_tool_call_preamble_all_private", False),
            umos=self.config.get("hide_tool_call_preamble_umos", []),
        )
        if self.config.get("hide_tool_call_preamble", False):
            self.tool_call_preamble.install()
        else:
            self.tool_call_preamble.terminate()

    def update_dashboard_setting(self, key: str, value: Any) -> None:
        """同步功能控制台修改的单个子配置，并按组热同步相关模块。

        严格白名单：只接受 DASHBOARD_SETTING_KEYS 中的键；列表值写入
        副本，前端对象不会继续引用 Runtime 配置。各组同步规则：
        - 身份元数据四项：同步追问模块，普通消息在下一次 LLM 请求读取；
        - 合并转发长度：重新配置 ForwardNodesModule，无需重启插件；
        - 群聊压缩模型：调用现有 configure()；
        - 图片历史转述开关：真实关闭时立即取消在途后台任务；
        - 输出限制四项：统一调用 OutputLengthLimiterModule.configure()；
        - 过场白范围三项：统一调用 ToolCallPreambleModule.configure()；
        - 引用媒体增强：热同步 QuotedBotMediaModule 与回复指向的原生 qq_official 来源识别；
        - 群唤醒范围与内置指令允许列表：重建共享 WakingCheck 链；
        - Issue 助手三项：调用现有配置同步入口（Token/UMO 不进日志）。
        """
        if key not in DASHBOARD_SETTING_KEYS:
            raise ValueError(f"未知的子配置: {key}")
        default = DEFAULT_CONFIG.get(key)
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError("子开关值必须是布尔类型")
            self.config[key] = value
        elif isinstance(default, int):
            if type(value) is not int or value <= 0:
                raise ValueError("子配置数值必须是正整数")
            self.config[key] = value
        elif isinstance(default, list):
            if not isinstance(value, list):
                raise ValueError("子配置列表必须是数组")
            self.config[key] = list(value)
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError("子配置必须是字符串")
            self.config[key] = value
        else:  # pragma: no cover - 白名单键必须存在于 DEFAULT_CONFIG
            raise ValueError(f"未知的子配置: {key}")

        if key in (
            "account_nickname_display", "account_nickname_only",
            "group_member_identity_display", "birthday_info_display",
        ):
            self._configure_identity_follow_up()
        elif key in _FORWARD_LENGTH_SETTING_KEYS:
            self.forward_nodes.configure(
                target_length=self.config.get(
                    "forward_node_max_length", FORWARD_NODE_MAX_LENGTH_DEFAULT
                ),
                hard_limit=self.config.get(
                    "forward_node_hard_limit", FORWARD_NODE_HARD_LIMIT_DEFAULT
                ),
            )
        elif key == "group_chat_context_compress_provider_id":
            self._configure_group_chat_context_optimizer()
        elif key in _OUTPUT_LENGTH_SETTING_KEYS:
            self.output_length_limiter.configure(
                whitelist_umos=self.config.get("output_length_limit_whitelist_umos", []),
                max_chars=self.config.get(
                    "output_length_limit_max_chars",
                    DEFAULT_OUTPUT_LENGTH_LIMIT,
                ),
                provider_id=self.config.get("output_length_limit_provider_id", ""),
                persona_id=self.config.get("output_length_limit_persona_id", ""),
            )
        elif key in _WAKING_SETTING_KEYS:
            self._configure_waking_check_chain()
        elif key in _ISSUE_ASSISTANT_SETTING_KEYS:
            self._configure_issue_assistant()
        elif key in _PARALLEL_TOOL_SETTING_KEYS:
            self._configure_parallel_tool_use()
        elif key in _PROVIDER_SESSION_HEADER_SETTING_KEYS:
            self._configure_provider_session_headers()
        elif key in _TOOL_CALL_PREAMBLE_SETTING_KEYS:
            self._configure_tool_call_preamble()
        elif key in _REPLY_TARGET_SETTING_KEYS:
            self._configure_quoted_bot_media()
        elif key == "image_history_caption_enabled":
            self.image_history_context.configure_caption(
                value and self.config.get("optimize_image_history_context", False)
            )
            self._configure_quoted_bot_media()

    async def sanitize_request(self, event: Any, req: Any) -> None:
        lifecycle_token = self._lifecycle_token
        if not self._is_lifecycle_current(lifecycle_token):
            return
        self.begin_request_activity(event)
        self._sync_model_history_view()
        self._sync_reply_target_history()
        if self.config.get("optimize_long_reply_context", False):
            self.long_reply_context.bind_request_event(event, req)
        image_history_enabled = bool(
            self.config.get("optimize_image_history_context", False)
        )
        self.image_history_context.configure_caption(
            image_history_enabled
            and self.config.get("image_history_caption_enabled", False)
        )
        tool_history_enabled = bool(
            self.config.get("optimize_tool_history_context", False)
        )
        long_reply_enabled = bool(
            self.config.get("optimize_long_reply_context", False)
        )
        group_concurrency_enabled = bool(
            self.config.get("unlock_group_sender_concurrency", False)
        )
        if group_concurrency_enabled and bool(
            getattr(self.group_sender_concurrency, "_installed", False)
        ):
            # 旧版包装必须在图片/工具历史清理和回复目标等模块改写请求前
            # 捕获数据库原稿；新版由每回合 Writer 自己保存创建时的基线。
            self.group_sender_concurrency.capture_base_snapshot(event, req)
        image_history_will_change = (
            bool(getattr(self.image_history_context, "_installed", False))
            != image_history_enabled
        )
        tool_history_will_change = (
            bool(getattr(self.tool_history_context, "_installed", False))
            != tool_history_enabled
        )
        if image_history_will_change or tool_history_will_change:
            self._rebuild_history_save_chain(
                image_history_enabled=image_history_enabled,
                tool_history_enabled=tool_history_enabled,
                long_reply_enabled=long_reply_enabled,
                group_concurrency_enabled=group_concurrency_enabled,
            )
        elif image_history_enabled:
            self.image_history_context.install()
        else:
            self.image_history_context.terminate()

        if tool_history_enabled:
            self.tool_history_context.install()
        else:
            self.tool_history_context.terminate()

        if image_history_enabled and not self.model_history_view.host_supports_view():
            self.image_history_context.sanitize_request(req)
        if tool_history_enabled and not self.model_history_view.host_supports_view():
            self.tool_history_context.sanitize_request(req)

        self._configure_quoted_image_input()
        if self.config.get("optimize_quoted_image_input", False):
            await self.quoted_image_input.optimize(event, req)
            if not self._is_lifecycle_current(lifecycle_token):
                return

        self._configure_quoted_bot_media()
        if self.config.get("optimize_reply_target_history", False) and self.config.get(
            "reply_target_media_enhance", False
        ):
            await self.quoted_bot_media.optimize(event, req)
            if not self._is_lifecycle_current(lifecycle_token):
                return

        self.image_history_context.start_caption(
            context=self.context,
            event=event,
            req=req,
            config=self.config,
            image_caption=(
                self.image_caption
                if self.config.get("optimize_image_caption", False)
                else None
            ),
        )

        if self.config.get("optimize_dynamic_system_prompt", False):
            self.dynamic_system_prompt.install()
        else:
            self.dynamic_system_prompt.terminate()

        send_message_to_user_enabled = self.config.get(
            "optimize_send_message_to_user",
            False,
        )
        output_length_limit_enabled = self.config.get(
            "output_length_limit_enabled",
            False,
        )
        if output_length_limit_enabled:
            self.output_length_limiter.configure(
                whitelist_umos=self.config.get("output_length_limit_whitelist_umos", []),
                max_chars=self.config.get(
                    "output_length_limit_max_chars",
                    DEFAULT_OUTPUT_LENGTH_LIMIT,
                ),
                provider_id=self.config.get("output_length_limit_provider_id", ""),
                persona_id=self.config.get("output_length_limit_persona_id", ""),
            )

        send_message_to_user_will_change = (
            bool(getattr(self.send_message_to_user, "_installed", False))
            != send_message_to_user_enabled
        )
        output_length_limit_will_change = (
            bool(getattr(self.output_length_limiter, "_installed", False))
            != output_length_limit_enabled
        )
        if send_message_to_user_will_change or output_length_limit_will_change:
            self._terminate_group_sender_concurrency(
                preserve_state=group_concurrency_enabled,
            )
            if output_length_limit_enabled and (
                send_message_to_user_will_change or output_length_limit_will_change
            ):
                # 共享链重排时需要让输出清洗重新位于 send_message_to_user 外层，
                # 但不能取消已经在等待清洗模型的旧请求。
                self.output_length_limiter.terminate(
                    cancel_pending=False,
                )
            elif output_length_limit_will_change:
                self.output_length_limiter.terminate(cancel_pending=True)
            if send_message_to_user_will_change:
                self.send_message_to_user.terminate()
            if send_message_to_user_enabled:
                self.send_message_to_user.install()
            if output_length_limit_enabled:
                self.output_length_limiter.install()
        else:
            if send_message_to_user_enabled:
                self.send_message_to_user.install()
            if output_length_limit_enabled:
                self.output_length_limiter.install()

        if send_message_to_user_enabled:
            self.send_message_to_user.prepare_request(event, req)

        self._configure_issue_assistant()
        await self.issue_assistant.prepare_request(event, req)
        if not self._is_lifecycle_current(lifecycle_token):
            return

        # 每个请求复核一次过场白门卫：开销很小，且能在本请求 step 之前生效。
        self._configure_tool_call_preamble()

        self.reply_target_history.sanitize_request(req)

        if self.config.get("fix_deepseek_v4_400", False):
            self.deepseek_v4_400.install()
        else:
            self.deepseek_v4_400.terminate()

        # 供应商会话请求头：每个请求复核一次，热添加的供应商与 Gemini
        # set_key 重建的客户端在进门时由包装器懒挂钩。
        self._configure_provider_session_headers()

        if (
            self.config.get("parallel_tool_use_enabled", False)
            or getattr(self.parallel_tool_use, "_installed", False)
            or getattr(self.parallel_tool_use, "_yielded_tool", None) is not None
        ):
            # 每个 LLM 请求复核并发工具注册：插件动态加载/卸载不会通知本插件，
            # 同名第三方对象的出现或消失都在这里按让名/自愈规则收敛。
            self._configure_parallel_tool_use()

        forward_nodes_enabled = self.config.get("optimize_forward_nodes", False)
        long_reply_enabled = bool(
            self.config.get("optimize_long_reply_context", False)
        )
        forward_nodes_will_change = (
            bool(getattr(self.forward_nodes, "_installed", False))
            != forward_nodes_enabled
        )
        long_reply_will_change = (
            bool(getattr(self.long_reply_context, "_installed", False))
            != long_reply_enabled
        )
        if forward_nodes_will_change or long_reply_will_change:
            self._terminate_group_sender_concurrency(
                preserve_state=group_concurrency_enabled,
            )
            self.long_reply_context.terminate(
                preserve_state=long_reply_enabled,
            )
            self.forward_nodes.terminate()
            if forward_nodes_enabled:
                self.forward_nodes.install()
            if long_reply_enabled:
                self.long_reply_context.install()

        if group_concurrency_enabled:
            self._install_group_sender_concurrency()
        else:
            self._terminate_group_sender_concurrency()
        self._sync_gemini_request_headers()

        if self.config.get("provide_group_identity_tools", False):
            self.group_identity_tools.install()
        else:
            self.group_identity_tools.terminate()

        self._configure_group_chat_context_optimizer()

        self._configure_waking_check_chain(lifecycle_token=lifecycle_token)
        self._configure_auto_cache_cleanup()

        identity_metadata_enabled = self.config.get(
            "optimize_identity_metadata", False
        )
        # 普通身份与追问共用同一份子配置，追问独立于群发送者并发安装。
        self._configure_identity_follow_up()

        if identity_metadata_enabled:
            await self.identity_metadata.optimize(
                event,
                req,
                **self._identity_metadata_options(),
            )
            if not self._is_lifecycle_current(lifecycle_token):
                return

    async def handle_plugin_error(
        self,
        event: Any,
        plugin_name: str,
        handler_name: str,
        error: BaseException,
        traceback_text: str,
    ) -> None:
        self.record_activity()
        self.issue_assistant.configure(
            enabled=self.config.get("issue_assistant_enabled", False),
            devkit_enabled=self.config.get("issue_assistant_devkit_enabled", False),
            github_token=self.config.get("issue_assistant_github_token", ""),
            target_umo=self.config.get("issue_assistant_target_umo", ""),
        )
        await self.issue_assistant.handle_plugin_error(
            event,
            plugin_name,
            handler_name,
            error,
            traceback_text,
        )

    async def issue_latest(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_latest(event)

    async def issue_draft(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_draft(event)

    async def issue_ignore(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_ignore(event)

    async def issue_analyze(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_analyze(event)

    async def issue_edit(self, event: Any, note: str) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_edit(event, note)

    async def issue_submit(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_submit(event)

    async def issue_cancel(self, event: Any) -> str:
        self._configure_issue_assistant()
        if not self.config.get("issue_assistant_enabled", False):
            return "AstrNa 自动报错分析与 Issue 助手尚未开启。"
        return await self.issue_assistant.command_cancel(event)

    def _configure_issue_assistant(self) -> None:
        self.issue_assistant.configure(
            enabled=self.config.get("issue_assistant_enabled", False),
            devkit_enabled=self.config.get("issue_assistant_devkit_enabled", False),
            github_token=self.config.get("issue_assistant_github_token", ""),
            target_umo=self.config.get("issue_assistant_target_umo", ""),
        )

    def _configure_parallel_tool_use(self) -> None:
        """按主开关与非空允许名单热安装或卸载并发工具。"""
        if getattr(self, "_closed", False):
            # 插件已终止：被 shield 保护的旧 Dashboard 保存任务不得重新激活并发工具。
            return
        allowlist = self.config.get("parallel_tool_use_allowlist", [])
        self.parallel_tool_use.configure(allowlist)
        enabled = bool(self.config.get("parallel_tool_use_enabled", False))
        if enabled and self.parallel_tool_use.allowlist:
            self.parallel_tool_use.install()
        else:
            self.parallel_tool_use.terminate()

    def _configure_provider_session_headers(self) -> None:
        """按主开关热安装或卸载供应商会话请求头，并同步两个子配置。"""
        if getattr(self, "_closed", False):
            # 插件已终止：被 shield 保护的旧 Dashboard 保存任务不得重新激活。
            return
        self.provider_session_headers.configure(
            extra_header_name=self.config.get("provider_session_headers_extra_name", ""),
            replace_user_agent=self.config.get(
                "provider_session_headers_user_agent", True
            ),
        )
        if self.config.get("provider_session_headers_enabled", False):
            self.provider_session_headers.install(self.context)
        else:
            self.provider_session_headers.terminate()

    def _configure_group_chat_context_optimizer(self) -> None:
        """统一同步群聊上下文优化：压缩模型、持久化回调与包装安装状态。"""
        if getattr(self, "_closed", False):
            # 插件已终止：被 shield 保护的旧 Dashboard 保存任务不得重新安装。
            return
        self.group_chat_context_optimizer.configure(
            provider_id=self.config.get(
                "group_chat_context_compress_provider_id", ""
            ),
        )
        self._configure_group_context_persist_callback()
        if self.config.get("optimize_group_chat_context", False):
            self.group_chat_context_optimizer.install()
        else:
            self.group_chat_context_optimizer.terminate()

    def _configure_group_context_persist_callback(self) -> None:
        if self.config.get("optimize_group_chat_context", False):
            self.long_reply_context.group_context_persist_callback = (
                self.group_chat_context_optimizer.persist_group_context
            )
        else:
            self.long_reply_context.group_context_persist_callback = None

    def _rebuild_history_save_chain(
        self,
        *,
        image_history_enabled: bool,
        tool_history_enabled: bool,
        long_reply_enabled: bool,
        group_concurrency_enabled: bool,
    ) -> None:
        """在历史清理开关变化时重建共享保存 wrapper 的外层顺序。"""

        # 先拆掉共享外层，再重新按 group -> long reply -> history cleaners 安装。
        self._terminate_group_sender_concurrency(
            preserve_state=group_concurrency_enabled,
        )
        self.long_reply_context.terminate(
            preserve_state=long_reply_enabled,
        )
        self.tool_history_context.terminate()
        self.image_history_context.terminate(
            preserve_state=image_history_enabled,
        )

        if image_history_enabled:
            self.image_history_context.install()
        if tool_history_enabled:
            self.tool_history_context.install()
        if long_reply_enabled:
            self.long_reply_context.install()
        if group_concurrency_enabled:
            self._install_group_sender_concurrency()
        self._sync_gemini_request_headers()

    def _configure_auto_cache_cleanup(self) -> None:
        enabled = self.config.get("auto_cleanup_astrbot_cache", False)
        self.auto_cache_cleanup.configure(enabled=enabled)
        if enabled:
            self.auto_cache_cleanup.start()
        else:
            self.auto_cache_cleanup.terminate()

    def _configure_waking_check_chain(
        self,
        *,
        lifecycle_token: object | None = None,
    ) -> None:
        """稳定维护内置指令与群聊唤醒控制共用的 WakingCheck 补丁链。"""
        if getattr(self, "_closed", False) or (
            lifecycle_token is not None
            and not self._is_lifecycle_current(lifecycle_token)
        ):
            return
        builtin_enabled = self.config.get("custom_builtin_commands_enabled", False)
        self.builtin_command_allowlist.configure(
            enabled=builtin_enabled,
            allowlist=self.config.get("custom_builtin_commands_allowlist", []),
        )
        self.group_wake_suppression.configure(
            disable_at_bot_wake=self.config.get("disable_group_at_bot_wake", False),
            disable_at_bot_wake_all_groups=self.config.get(
                "disable_group_at_bot_wake_all_groups",
                False,
            ),
            disable_at_bot_wake_group_ids=self.config.get(
                "disable_group_at_bot_wake_group_ids",
                [],
            ),
            disable_reply_to_bot_wake=self.config.get(
                "disable_group_reply_to_bot_wake",
                False,
            ),
            disable_reply_to_bot_wake_all_groups=self.config.get(
                "disable_group_reply_to_bot_wake_all_groups",
                False,
            ),
            disable_reply_to_bot_wake_group_ids=self.config.get(
                "disable_group_reply_to_bot_wake_group_ids",
                [],
            ),
        )
        group_wake_enabled = self.group_wake_suppression.has_active_rules
        builtin_will_change = (
            bool(getattr(self.builtin_command_allowlist, "_installed", False))
            != bool(builtin_enabled)
        )
        group_wake_will_change = (
            bool(getattr(self.group_wake_suppression, "_installed", False))
            != group_wake_enabled
        )

        if builtin_will_change or group_wake_will_change:
            # 补丁链固定为原生 -> 白名单 -> 群聊唤醒控制，重排时反向拆除。
            self.group_wake_suppression.terminate()
            self.builtin_command_allowlist.terminate()
        if builtin_enabled:
            self.builtin_command_allowlist.install()
        if group_wake_enabled:
            self.group_wake_suppression.install()

    async def on_astrbot_loaded(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._configure_auto_cache_cleanup()
        # 全部插件加载完成后复核并发工具注册：后加载插件的同名 @llm_tool 会
        # 经 AstrBot add_func 按名删除我们的注册对象，需要在此让名或自愈。
        self._configure_parallel_tool_use()
        # 同样复核供应商会话请求头：其他插件加载可能新建 provider 实例。
        self._configure_provider_session_headers()

    def record_activity(self) -> None:
        self.auto_cache_cleanup.mark_activity()

    def begin_activity(self) -> None:
        self.auto_cache_cleanup.begin_activity()

    def end_activity(self) -> None:
        self.auto_cache_cleanup.end_activity()

    def begin_request_activity(self, event: Any | None = None) -> None:
        if event is None:
            self.auto_cache_cleanup.begin_request_activity()
            return
        key = id(event)
        current = self._request_activity_events.get(key)
        if current is not None and _event_reference(current[1]) is event:
            return

        self.auto_cache_cleanup.begin_request_activity()
        owner_token = self._request_activity_owner_token
        runtime_ref = weakref.ref(self)

        def on_event_gc(_event_ref: Any) -> None:
            runtime = runtime_ref()
            if runtime is None:
                return
            marker = runtime._request_activity_events.get(key)
            if marker is not None and marker[0] is owner_token and marker[1] is _event_ref:
                runtime._request_activity_events.pop(key, None)

        try:
            event_ref: Any = weakref.ref(event, on_event_gc)
        except TypeError:
            # 少数兼容桩不可弱引用时，直到对应 end hook 到达前保留强引用。
            event_ref = event
        self._request_activity_events[key] = (owner_token, event_ref)

    def end_request_activity(self, event: Any | None = None) -> None:
        if event is None:
            self.auto_cache_cleanup.end_request_activity()
            return
        key = id(event)
        marker = self._request_activity_events.get(key)
        if marker is None or marker[0] is not self._request_activity_owner_token:
            return
        if _event_reference(marker[1]) is not event:
            return
        self._request_activity_events.pop(key, None)
        self.auto_cache_cleanup.end_request_activity()

    def begin_send_activity(self) -> None:
        self.auto_cache_cleanup.begin_send_activity()

    def end_send_activity(self) -> None:
        self.auto_cache_cleanup.end_send_activity()

    def _is_lifecycle_current(self, lifecycle_token: object) -> bool:
        return (
            not getattr(self, "_closed", False)
            and lifecycle_token is getattr(self, "_lifecycle_token", None)
        )

    async def terminate(self) -> None:
        self._closed = True
        self._lifecycle_token = object()
        # 共享唤醒链必须在第一个 await 前拆除，避免旧 Runtime 继续占用全局入口。
        self.model_history_view.terminate()
        self.group_wake_suppression.terminate()
        self.builtin_command_allowlist.terminate()
        self.parallel_tool_use.terminate()
        # 会话请求头必须在第一个 await 前拆除，避免中途异常把钩子残留在 httpx 客户端里。
        self.provider_session_headers.terminate()
        # 过场白门卫必须在第一个 await 前停用，避免卸载后继续扣住文字。
        self.tool_call_preamble.terminate()
        self.quoted_image_input.terminate()
        self.reply_target_history.set_self_quote_detector(None)
        self.reply_target_history.terminate()
        self.quoted_bot_media.terminate()
        # 群聊优化必须在首个 await 前停用，避免卸载期间继续收集新增消息。
        self.group_chat_context_optimizer.terminate()
        self.gemini_request_headers.terminate()
        # 追问身份与全局入口同批拆除，首个 await 前失效旧代并清理登记。
        self.identity_follow_up.terminate()
        self.image_history_context.terminate()
        self._terminate_group_sender_concurrency()
        await self.issue_assistant.terminate()
        self.long_reply_context.terminate()
        self.forward_nodes.terminate()
        self.dynamic_system_prompt.terminate()
        self.tool_history_context.terminate()
        self.image_caption.terminate()
        self.send_message_to_user.terminate()
        self.output_length_limiter.terminate()
        self.group_identity_tools.terminate()
        self.deepseek_v4_400.terminate()
        self.auto_cache_cleanup.terminate()
        self._request_activity_events.clear()
        await asyncio.gather(
            self.group_chat_context_optimizer.drain_pending_operations(timeout=0.05),
            self.output_length_limiter.drain_pending_operations(timeout=0.05),
            return_exceptions=True,
        )


def merge_config(config: dict | None) -> dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if not config:
        return merged

    if "optimize_identity_metadata" not in config and "identity_metadata" in config:
        merged["optimize_identity_metadata"] = bool(config["identity_metadata"])

    for key, default_value in merged.items():
        if key not in config:
            continue
        if isinstance(default_value, bool):
            merged[key] = bool(config[key])
        else:
            merged[key] = config[key]

    return merged


def _migrate_output_length_whitelist_config(config: dict | None) -> None:
    if not isinstance(config, dict):
        return
    key = "output_length_limit_whitelist_umos"
    if key not in config or isinstance(config[key], list):
        return
    # AstrBot 不会按新 Schema 自动转换旧值；同步修改共享配置对象，避免 WebUI
    # 把旧字符串当成字符列表展示。用户下次保存配置时会自然写回新格式。
    config[key] = normalize_whitelist_umo_items(config[key])


def _event_reference(reference: Any) -> Any:
    if isinstance(reference, weakref.ReferenceType):
        try:
            return reference()
        except Exception:  # noqa: BLE001
            return None
    return reference
