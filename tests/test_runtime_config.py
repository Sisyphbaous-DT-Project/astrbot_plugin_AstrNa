from __future__ import annotations

from astrna.runtime import merge_config


def test_merge_config_keeps_defaults_for_missing_values():
    config = merge_config({})

    assert config == {
        "fix_deepseek_v4_400": False,
        "optimize_identity_metadata": False,
        "account_nickname_display": False,
        "account_nickname_only": False,
        "group_member_identity_display": False,
        "birthday_info_display": False,
        "optimize_forward_nodes": False,
        "forward_node_max_length": 1000,
        "forward_node_hard_limit": 1200,
        "optimize_long_reply_context": False,
        "optimize_dynamic_system_prompt": False,
        "optimize_image_history_context": False,
        "image_history_caption_enabled": False,
        "image_history_caption_provider_id": "",
        "optimize_tool_history_context": False,
        "optimize_quoted_image_input": False,
        "optimize_image_caption": False,
        "optimize_send_message_to_user": False,
        "output_length_limit_enabled": False,
        "output_length_limit_whitelist_umos": [],
        "output_length_limit_max_chars": 50,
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
        "unlock_group_sender_concurrency": False,
        "optimize_group_chat_context": False,
        "group_chat_context_compress_provider_id": "",
        "issue_assistant_enabled": False,
        "issue_assistant_devkit_enabled": False,
        "issue_assistant_github_token": "",
        "issue_assistant_target_umo": "",
        "auto_cleanup_astrbot_cache": False,
        "custom_builtin_commands_enabled": False,
        "custom_builtin_commands_allowlist": [],
    }


def test_merge_config_can_enable_modules():
    config = merge_config(
        {
            "fix_deepseek_v4_400": True,
            "optimize_identity_metadata": True,
            "account_nickname_display": True,
            "account_nickname_only": True,
            "group_member_identity_display": True,
            "birthday_info_display": True,
            "optimize_forward_nodes": True,
            "forward_node_max_length": 800,
            "forward_node_hard_limit": 900,
            "optimize_long_reply_context": True,
            "optimize_dynamic_system_prompt": True,
            "optimize_image_history_context": True,
            "image_history_caption_enabled": True,
            "image_history_caption_provider_id": "vision-provider",
            "optimize_tool_history_context": True,
            "optimize_quoted_image_input": True,
            "optimize_image_caption": True,
            "optimize_send_message_to_user": True,
            "output_length_limit_enabled": True,
            "output_length_limit_whitelist_umos": [
                "aiocqhttp:GroupMessage:123",
                "aiocqhttp:PrivateMessage:456",
            ],
            "output_length_limit_max_chars": 80,
            "output_length_limit_provider_id": "clean-provider",
            "output_length_limit_persona_id": "persona-1",
            "hide_tool_call_preamble": True,
            "hide_tool_call_preamble_all_groups": True,
            "hide_tool_call_preamble_all_private": False,
            "hide_tool_call_preamble_umos": ["aiocqhttp:GroupMessage:789"],
            "provide_group_identity_tools": True,
            "parallel_tool_use_enabled": True,
            "parallel_tool_use_allowlist": ["search", "weather"],
            "provider_session_headers_enabled": True,
            "provider_session_headers_user_agent": False,
            "provider_session_headers_extra_name": "x-session-id",
            "optimize_reply_target_history": True,
            "reply_target_media_enhance": True,
            "disable_group_at_bot_wake": True,
            "disable_group_at_bot_wake_all_groups": False,
            "disable_group_at_bot_wake_group_ids": ["123", "456"],
            "disable_group_reply_to_bot_wake": True,
            "disable_group_reply_to_bot_wake_all_groups": True,
            "disable_group_reply_to_bot_wake_group_ids": ["ignored"],
            "unlock_group_sender_concurrency": True,
            "optimize_group_chat_context": True,
            "group_chat_context_compress_provider_id": "compress-provider",
            "issue_assistant_enabled": True,
            "issue_assistant_devkit_enabled": True,
            "issue_assistant_github_token": "github_pat_secret",
            "issue_assistant_target_umo": "aiocqhttp:PrivateMessage:1719500341",
            "auto_cleanup_astrbot_cache": True,
            "custom_builtin_commands_enabled": True,
            "custom_builtin_commands_allowlist": ["sid", "reset"],
        }
    )

    assert config == {
        "fix_deepseek_v4_400": True,
        "optimize_identity_metadata": True,
        "account_nickname_display": True,
        "account_nickname_only": True,
        "group_member_identity_display": True,
        "birthday_info_display": True,
        "optimize_forward_nodes": True,
        "forward_node_max_length": 800,
        "forward_node_hard_limit": 900,
        "optimize_long_reply_context": True,
        "optimize_dynamic_system_prompt": True,
        "optimize_image_history_context": True,
        "image_history_caption_enabled": True,
        "image_history_caption_provider_id": "vision-provider",
        "optimize_tool_history_context": True,
        "optimize_quoted_image_input": True,
        "optimize_image_caption": True,
        "optimize_send_message_to_user": True,
        "output_length_limit_enabled": True,
        "output_length_limit_whitelist_umos": [
            "aiocqhttp:GroupMessage:123",
            "aiocqhttp:PrivateMessage:456",
        ],
        "output_length_limit_max_chars": 80,
        "output_length_limit_provider_id": "clean-provider",
        "output_length_limit_persona_id": "persona-1",
        "hide_tool_call_preamble": True,
        "hide_tool_call_preamble_all_groups": True,
        "hide_tool_call_preamble_all_private": False,
        "hide_tool_call_preamble_umos": ["aiocqhttp:GroupMessage:789"],
        "provide_group_identity_tools": True,
        "parallel_tool_use_enabled": True,
        "parallel_tool_use_allowlist": ["search", "weather"],
        "provider_session_headers_enabled": True,
        "provider_session_headers_user_agent": False,
        "provider_session_headers_extra_name": "x-session-id",
        "optimize_reply_target_history": True,
        "reply_target_media_enhance": True,
        "disable_group_at_bot_wake": True,
        "disable_group_at_bot_wake_all_groups": False,
        "disable_group_at_bot_wake_group_ids": ["123", "456"],
        "disable_group_reply_to_bot_wake": True,
        "disable_group_reply_to_bot_wake_all_groups": True,
        "disable_group_reply_to_bot_wake_group_ids": ["ignored"],
        "unlock_group_sender_concurrency": True,
        "optimize_group_chat_context": True,
        "group_chat_context_compress_provider_id": "compress-provider",
        "issue_assistant_enabled": True,
        "issue_assistant_devkit_enabled": True,
        "issue_assistant_github_token": "github_pat_secret",
        "issue_assistant_target_umo": "aiocqhttp:PrivateMessage:1719500341",
        "auto_cleanup_astrbot_cache": True,
        "custom_builtin_commands_enabled": True,
        "custom_builtin_commands_allowlist": ["sid", "reset"],
    }


def test_merge_config_supports_old_identity_metadata_key():
    config = merge_config({"identity_metadata": True})

    assert config["optimize_identity_metadata"] is True


def test_runtime_migrates_legacy_output_whitelist_for_list_editor(fakes):
    first = "aiocqhttp:GroupMessage:123"
    second = "aiocqhttp:PrivateMessage:456"
    config = {
        "output_length_limit_whitelist_umos": f" {first}，\n{second};{first} ",
    }

    runtime = fakes.build_runtime(config)

    assert config["output_length_limit_whitelist_umos"] == [first, second]
    assert runtime.config["output_length_limit_whitelist_umos"] == [first, second]
    assert runtime.output_length_limiter.whitelist_umos == {first, second}


def test_long_reply_group_context_persist_callback_follows_optimizer_switch(fakes):
    disabled_runtime = fakes.build_runtime(
        {
            "optimize_long_reply_context": True,
            "optimize_group_chat_context": False,
        },
    )
    assert disabled_runtime.long_reply_context.group_context_persist_callback is None

    enabled_runtime = fakes.build_runtime(
        {
            "optimize_long_reply_context": True,
            "optimize_group_chat_context": True,
            "group_chat_context_compress_provider_id": "compress-provider",
        },
    )
    assert (
        enabled_runtime.long_reply_context.group_context_persist_callback
        == enabled_runtime.group_chat_context_optimizer.persist_group_context
    )
