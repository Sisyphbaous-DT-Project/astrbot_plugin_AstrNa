"""AstrNa 功能控制台的目录与安全状态服务。

本模块只负责两件事：

1. 生成全部主开关的静态文案与安全状态摘要（绝不包含 Token、UMO、
   群号等敏感原文）。
2. 校验并应用单个主开关的修改，写回共享配置对象、持久化，并同步
   Runtime 的合并配置副本。

页面不创建第二套配置，全部状态来自 AstrBot 注入的同一个配置对象。
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any

# 胶卷顺序即功能展示顺序，与需求表一致。
SWITCH_KEYS: tuple[str, ...] = (
    "fix_deepseek_v4_400",
    "optimize_identity_metadata",
    "optimize_forward_nodes",
    "optimize_long_reply_context",
    "optimize_dynamic_system_prompt",
    "optimize_image_history_context",
    "optimize_tool_history_context",
    "optimize_quoted_image_input",
    "optimize_group_chat_context",
    "optimize_image_caption",
    "optimize_send_message_to_user",
    "output_length_limit_enabled",
    "hide_tool_call_preamble",
    "provide_group_identity_tools",
    "parallel_tool_use_enabled",
    "provider_session_headers_enabled",
    "optimize_reply_target_history",
    "disable_group_at_bot_wake",
    "disable_group_reply_to_bot_wake",
    "unlock_group_sender_concurrency",
    "auto_cleanup_astrbot_cache",
    "custom_builtin_commands_enabled",
    "issue_assistant_enabled",
)


def _feature(
    key: str,
    name: str,
    tagline: str,
    summary: str,
    scenes: tuple[str, ...],
    notices: tuple[str, ...],
    *,
    experimental: bool = False,
    confirm_before_enable: bool = False,
) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "tagline": tagline,
        "summary": summary,
        "scenes": list(scenes),
        "notices": list(notices),
        "experimental": experimental,
        "confirm_before_enable": confirm_before_enable,
    }


FEATURES: tuple[dict[str, Any], ...] = (
    _feature(
        "fix_deepseek_v4_400",
        "修复 DeepSeek v4 400 报错",
        "解决使用 DeepSeek V4（含中转或代理模型名）时常见的 400 报错。",
        "用 DeepSeek V4 聊着聊着突然报 400，往往是历史记录或代理模型名格式不合它胃口。开启后 AstrNa 会在发请求前悄悄帮你理顺，让对话继续顺畅进行。",
        ("使用 DeepSeek V4 系列模型或中转代理模型名时", "对话变长或总结后突然报 400 时"),
        ("不改动你发的消息内容", "不影响旧版 DeepSeek 及其他模型"),
    ),
    _feature(
        "optimize_identity_metadata",
        "优化身份元数据",
        "把发消息人的身份信息整理得清清楚楚并随对话保存，聊久了也不会认错人。",
        "把散落在消息里的发送者信息整理成工整清晰的身份档案，连同回答途中的追问一起留进历史，还可以按需补充真实昵称、群身份和生日。",
        ("拟人 Bot 需要稳稳记住群友身份时", "希望多轮聊天和中途追问都不串人时"),
        ("需先开启 AstrBot 自带的“用户识别”才会生效", "真实昵称、群身份、生日等子项可在「功能设置」里开关"),
    ),
    _feature(
        "optimize_forward_nodes",
        "优化合并转发",
        "自动拆短过长的合并转发消息，发不出去时逐步拆小重试，尽量完整送到。",
        "超长回复塞进一条合并转发里很容易被平台拒收。AstrNa 会按自然断点拆得更舒服，发送失败时还会自动拆小重试，实在不行再退回普通分段发出。",
        ("Bot 经常输出长文并走合并转发时",),
        ("平时没触发合并转发时不会干预", "每条转发的字数上限可在「功能设置」里调整"),
    ),
    _feature(
        "optimize_long_reply_context",
        "优化超长回复上下文",
        "长回复被合并转发或分段改写后，帮 Bot 把完整原文记在脑子里。",
        "Bot 的长回复经合并转发或分段插件处理后，记进历史的内容有时会残缺，聊到后面自己都忘了说过啥。开启后会尽量把完整原文留给后续对话。",
        ("希望 Bot 后面接着聊时还记得自己刚写过的长回复",),
        ("只记 Bot 自己的长回复，不展开群友发的合并转发",),
    ),
    _feature(
        "optimize_dynamic_system_prompt",
        "AstrBot插件缓存优化",
        "自动把其他插件塞进系统提示词里的动态内容挪走，减少提示词缓存失效。",
        "不少插件喜欢每轮往系统提示词里塞变化的内容，导致提示词缓存反复作废。AstrNa 会把固定人设留在原位，把动态变化的部分挪到更合适的地方，帮支持缓存的模型省钱提速。",
        ("装了多个会改系统提示词的插件、且模型支持缓存时",),
        ("拿不准的复杂改动会保守跳过，不乱动提示词",),
    ),
    _feature(
        "optimize_image_history_context",
        "优化图片历史上下文",
        "把聊天记录里的旧图换成简短占位文字，可选后台顺手转文字，省 token 也不失忆。",
        "聊过的旧图每轮反复传给模型非常吃 token。开启后会把旧图收成轻量占位符，只让本轮新图完整入眼；再开后台转述，还能把图片大意留进历史。",
        ("经常在对话里发图、想明显省 token 时",),
        ("本轮新发和刚引用的图片仍会完整看清", "后台转述失败或超时会自动退回占位符"),
    ),
    _feature(
        "optimize_tool_history_context",
        "优化工具调用历史上下文",
        "本轮工具结果完整保留，答完后把旧的大段结果缩成短占位符，大幅省 token。",
        "搜索、读网页这类工具返回动辄几千字，留在历史里每轮都在烧钱。AstrNa 会在 Bot 回答完后把旧结果轻轻收起来，避免后续对话越聊越贵。",
        ("经常调用搜索、查网页等长结果工具时",),
        ("开启后不能直接追问旧结果里的细节，需要时 Bot 会重新查",),
    ),
    _feature(
        "optimize_quoted_image_input",
        "优化引用图片视觉输入",
        "群友引用图片提问却提示“看不到图”时，自动把漏掉或下载失败的引用图补回来。",
        "群友引用一张图问 Bot，有时候图片会中途漏传或下载失败，模型只能盲猜。AstrNa 会帮它把当前引用的图重新找回来补给模型看。",
        ("群友经常引用图片提问，但 Bot 总说看不到图时",),
        ("不恢复久远历史图，也不展开合并转发里的图片", "依赖平台能取到引用附件，可能会略微增加本轮图片消耗"),
    ),
    _feature(
        "optimize_group_chat_context",
        "群聊上下文优化",
        "用便宜小模型筛选相关群聊记录并总结要点，再补齐刚冒出来的新消息。",
        "活跃群里消息刷得飞快，全塞给主模型既贵又容易跑偏。AstrNa 会让小模型先挑出真正相关的话题和要点，并补上刚发的新消息，让 Bot 接得上话又省心。",
        ("群聊很热闹，希望 Bot 跟得上话题又不想 token 爆炸时",),
        (
            "需先开启 AstrBot 自带的“群聊上下文感知”",
            "建议在「功能设置」里选一个便宜快速的小模型；留空则保留最近最多 20 条原文",
        ),
    ),
    _feature(
        "optimize_image_caption",
        "更好的图像转述",
        "让图片转述模型带着你当前的问题和引用文字去看图，描述更抓重点。",
        "普通图片转述只顾着泛泛描述画面，常常漏掉你真正想问的细节。开启后会把当前问题和引用内容一并交给转述模型，回答更切题。",
        ("主模型本身不能直接看图、需要走图片转述时",),
        ("只在主模型非多模态、走独立图片转述时生效",),
    ),
    _feature(
        "optimize_send_message_to_user",
        "优化send_message_to_user工具",
        "把模型误用工具发出的普通聊天文本拉回正常回复流程。",
        "模型偶尔会错用发送工具直接把普通回复发出去，绕开分段、表情包、合并转发等插件。开启后会自动把它拉回正轨，让你的输出插件照常生效。",
        ("装了分段、表情包、合并转发等输出插件，偶尔发现不生效时",),
        ("为让输出插件接住，普通聊天会关闭本轮流式输出", "图片、语音和跨会话主动消息不受影响"),
    ),
    _feature(
        "output_length_limit_enabled",
        "输出字数限制",
        "Bot 突然话痨、复读或输出过长时，让小模型按当前人设帮忙精简成短回复。",
        "模型偶尔抽风写出大段草稿或重复废话，很破坏聊天氛围。开启后一旦超字数，就请清洗模型按人设提炼成自然短句再发出。",
        ("拟人 Bot 需要保持简短自然的聊天节奏时",),
        (
            "非白名单会话会关闭本轮流式输出；实时语音和后台定时任务不受限制",
            "清洗模型留空或调用失败时会直接按字数截断",
            "白名单、字数上限、清洗模型和参考人格可在「功能设置」里调整",
        ),
    ),
    _feature(
        "hide_tool_call_preamble",
        "隐藏工具调用前的过场白",
        "让 Bot 调用工具前顺口说的“我去查一下”不再发到群里，只发最终结果。",
        "查资料前先发一句“稍等我去查一下”，既打断聊天又刷屏。开启后这些过渡话会被悄悄扣下，等 Bot 干完活直接把答案发出来。",
        ("Bot 经常调工具，不希望群里刷满“我去查查”时",),
        (
            "流式输出不生效；只对 AstrBot 本地 Agent 生效",
            "需在「功能设置」里勾选生效范围（群聊/私聊/指定会话）才会起作用",
        ),
    ),
    _feature(
        "provide_group_identity_tools",
        "提供群身份查询工具",
        "给 Bot 装上按需查询工具，需要时再去查群身份、头衔、等级或群友生日。",
        "不用每轮都把全群资料硬塞进上下文占 token，而是给 Bot 一套小工具，等它真想知道谁是群主、谁快过生日时自己去查，既省事又准确。",
        ("希望 Bot 能查群身份和群友生日，又不想每轮占上下文时",),
        ("只查当前群，生日不含年份；仅支持可查群成员的平台",),
    ),
    _feature(
        "parallel_tool_use_enabled",
        "LLM 并发工具调用",
        "让 Bot 一次同时跑多个互不干扰的工具，不用排着队干等。",
        "查天气、搜资料这类互不依赖的小活，一个个排队跑太慢了。开启后 Bot 可以同时派出多个工具一起干活，只放行你在名单里明确勾选的工具。",
        ("一轮对话里经常需要同时查多个互不依赖的资料时",),
        (
            "需先在「功能设置」里勾选允许并发的工具才会生效",
            "只建议勾选查资料类、互不干扰的工具；原有权限限制不变",
        ),
        experimental=True,
        confirm_before_enable=True,
    ),
    _feature(
        "provider_session_headers_enabled",
        "供应商会话请求头",
        "给发往模型上游的请求带上稳定的加密会话标识和真实客户端信息。",
        "兼容 opencode go 等要求携带会话头的上游接口，同时帮助支持它的上游优化路由与缓存命中。每个群聊和私聊都有稳定的加密标识，不泄露原始信息。",
        ("使用 opencode go 等要求会话头的上游时", "希望上游按会话优化缓存命中时"),
        ("会话标识经过加密摘要，不含原始群号或账号", "手动填过的自定义 User-Agent 不会被覆盖"),
    ),
    _feature(
        "optimize_reply_target_history",
        "优化回复历史标记",
        "给模型补上一句清晰的中文说明，帮它在热闹群里分清“谁在回复谁”。",
        "群聊里大家你引我、我引你，模型很容易把说话人和被引用的人搞混。开启后会在发给模型前临时标明对话指向，还能选开「引用媒体增强」分清图片视频是谁发的。",
        ("群聊里经常出现多人引用、接话、追问时", "群友引用 Bot 发的图或视频，模型却以为是群友发的"),
        ("不改动实际发到聊天软件的消息", "QQ 官方 Bot 拿不到普通群友的引用发送者；可在「功能设置」里开启「引用媒体增强」"),
    ),
    _feature(
        "disable_group_at_bot_wake",
        "关闭群聊 @Bot 唤醒",
        "在指定群里，@Bot 不再直接触发默认回复，交给记录或主动回复等插件处理。",
        "有些群只想让 Bot 默默潜水、靠主动回复或指令互动，每次被 @ 就插话会太吵。开启后指定群的 @Bot 不再单独唤醒默认回复。",
        ("希望某些群里 @Bot 不再直接触发回复时",),
        ("仅群聊生效，唤醒词和有效指令不受影响", "生效范围可在「功能设置」里选全部群或指定群号"),
    ),
    _feature(
        "disable_group_reply_to_bot_wake",
        "关闭群聊引用 Bot 唤醒",
        "在指定群里，引用回复 Bot 的消息不再直接触发默认回复。",
        "不想群友随便引用一句 Bot 说过的话就把它喊出来，可以开启这个开关，让引用消息像普通群聊一样安静流过。",
        ("希望某些群里引用 Bot 不再直接触发回复时",),
        ("仅群聊生效，唤醒词和有效指令不受影响", "生效范围可在「功能设置」里选全部群或指定群号"),
    ),
    _feature(
        "unlock_group_sender_concurrency",
        "解锁群聊并发回复（实验性）",
        "⚠️ 实验性。让同群不同群友的提问在后台同时思考，发消息时仍按整轮排队不插话。",
        "默认情况下群里所有人排一队，一个人让 Bot 干重活，全群都得干等。开启后不同群友可以并行思考和调工具，发出时依然一轮轮整整齐齐，不会串台。",
        ("群里经常多人同时找 Bot 聊天，不想互相干等时",),
        (
            "实验性功能：普通群聊会自动关闭流式输出，若和其他改时序的插件冲突请先关闭",
            "同一人连发、私聊、定时任务和主动消息保持原有顺序",
        ),
        experimental=True,
        confirm_before_enable=True,
    ),
    _feature(
        "auto_cleanup_astrbot_cache",
        "自动清理 AstrBot 缓存",
        "每天零点趁 Bot 空闲时自动清理 AstrBot 临时缓存，帮硬盘瘦身，不碰日志。",
        "AstrBot 跑久了临时缓存会越积越多。开启后每天零点会等聊天空闲再自动清理，正忙就稍后重试，省心又不打扰对话。",
        ("长期挂着 AstrBot、不想缓存占满硬盘时",),
        ("只清磁盘临时缓存，不删日志，也不是直接降内存",),
    ),
    _feature(
        "custom_builtin_commands_enabled",
        "自定义开启 AstrBot 内置指令",
        "自由勾选保留哪些 AstrBot 自带基础指令，没选中的就不能用。",
        "不想让群友随便敲一堆内置指令，但又想留几个常用的？开启后可以自由挑出要放行的基础指令，原本的管理员权限和指令改名都照常有效。",
        ("只想开放部分 AstrBot 自带指令给群友时",),
        ("只管 AstrBot 自带基础指令，不影响第三方插件指令", "允许列表为空时，自带基础指令全部不可用"),
    ),
    _feature(
        "issue_assistant_enabled",
        "自动报错分析与 Issue 助手（实验性）",
        "⚠️ 实验性。插件报错时自动脱敏分析原因，经你确认后生成或提交 GitHub Issue。",
        "插件出 bug 不用自己硬啃长报错：开启后会自动遮盖敏感信息并请模型分析原因、写好 Issue 草稿，等你点头确认后再提交到 GitHub。",
        ("希望插件报错后快速搞清原因并整理成规范 Issue 时",),
        (
            "实验性功能：发给模型和 GitHub 前会自动脱敏，提交前仍建议人工过目",
            "接收提醒需在「功能设置」填通知 UMO，自动提交需填 GitHub Token",
        ),
        experimental=True,
        confirm_before_enable=True,
    ),
)

_FEATURE_BY_KEY = {feature["key"]: feature for feature in FEATURES}

# Dashboard 请求通常在同一个事件循环内运行，但插件重载和测试环境可能跨
# 线程/事件循环。线程锁只通过 to_thread 获取，不会阻塞事件循环。
_switch_lock = threading.Lock()
_pending_switch_tasks: set[asyncio.Task] = set()
_pending_switch_tasks_lock = threading.Lock()


class DashboardSwitchRollbackError(RuntimeError):
    """开关保存失败，且旧值也未能重新落盘。"""

    def __init__(self, original: BaseException, rollback: BaseException):
        super().__init__("配置保存失败，自动回滚也未能落盘")
        self.original = original
        self.rollback = rollback


def _truthy_flag(config: Mapping[str, Any], key: str) -> bool:
    return bool(config.get(key, False))


def _nonempty_text(config: Mapping[str, Any], key: str) -> bool:
    value = config.get(key, "")
    return isinstance(value, str) and bool(value.strip())


def _list_count(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key, [])
    if isinstance(value, list):
        return len(value)
    return 0


def _build_details(key: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """子配置安全摘要：只返回已配置/未配置、数量或数值，绝不返回敏感原文。"""
    if key == "optimize_identity_metadata":
        return {
            "account_nickname_display": _truthy_flag(config, "account_nickname_display"),
            "account_nickname_only": _truthy_flag(config, "account_nickname_only"),
            "group_member_identity_display": _truthy_flag(
                config, "group_member_identity_display"
            ),
            "birthday_info_display": _truthy_flag(config, "birthday_info_display"),
        }
    if key == "optimize_forward_nodes":
        return {
            "forward_node_max_length": config.get("forward_node_max_length"),
            "forward_node_hard_limit": config.get("forward_node_hard_limit"),
        }
    if key == "optimize_image_history_context":
        return {
            "caption_enabled": _truthy_flag(config, "image_history_caption_enabled"),
            "caption_provider_configured": _nonempty_text(
                config, "image_history_caption_provider_id"
            ),
        }
    if key == "optimize_group_chat_context":
        return {
            "compress_provider_configured": _nonempty_text(
                config, "group_chat_context_compress_provider_id"
            ),
        }
    if key == "output_length_limit_enabled":
        return {
            "whitelist_count": _list_count(config, "output_length_limit_whitelist_umos"),
            "max_chars": config.get("output_length_limit_max_chars"),
            "provider_configured": _nonempty_text(
                config, "output_length_limit_provider_id"
            ),
            "persona_configured": _nonempty_text(
                config, "output_length_limit_persona_id"
            ),
        }
    if key == "hide_tool_call_preamble":
        return {
            "all_groups": _truthy_flag(config, "hide_tool_call_preamble_all_groups"),
            "all_private": _truthy_flag(config, "hide_tool_call_preamble_all_private"),
            "umo_count": _list_count(config, "hide_tool_call_preamble_umos"),
        }
    if key == "optimize_reply_target_history":
        return {
            "reply_target_media_enhance": _truthy_flag(
                config, "reply_target_media_enhance"
            ),
        }
    if key == "disable_group_at_bot_wake":
        return {
            "all_groups": _truthy_flag(config, "disable_group_at_bot_wake_all_groups"),
            "group_id_count": _list_count(config, "disable_group_at_bot_wake_group_ids"),
        }
    if key == "disable_group_reply_to_bot_wake":
        return {
            "all_groups": _truthy_flag(
                config, "disable_group_reply_to_bot_wake_all_groups"
            ),
            "group_id_count": _list_count(
                config, "disable_group_reply_to_bot_wake_group_ids"
            ),
        }
    if key == "custom_builtin_commands_enabled":
        return {
            "allowlist_count": _list_count(config, "custom_builtin_commands_allowlist"),
        }
    if key == "parallel_tool_use_enabled":
        return {
            "allowlist_count": _list_count(config, "parallel_tool_use_allowlist"),
        }
    if key == "issue_assistant_enabled":
        return {
            "devkit_enabled": _truthy_flag(config, "issue_assistant_devkit_enabled"),
            "target_umo_configured": _nonempty_text(
                config, "issue_assistant_target_umo"
            ),
            "github_token_configured": _nonempty_text(
                config, "issue_assistant_github_token"
            ),
        }
    return {}


def _build_warnings(config: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    if _truthy_flag(config, "custom_builtin_commands_enabled") and not _list_count(
        config, "custom_builtin_commands_allowlist"
    ):
        warnings.append(
            "内置指令控制已开启但允许列表为空：全部 AstrBot Core 内置指令当前不可用。"
        )
    if _truthy_flag(config, "parallel_tool_use_enabled") and not _list_count(
        config, "parallel_tool_use_allowlist"
    ):
        warnings.append(
            "LLM 并发工具调用已开启但尚未选择允许并发的工具：批量工具当前不会注册。"
        )
    if _truthy_flag(config, "issue_assistant_enabled") and not _nonempty_text(
        config, "issue_assistant_target_umo"
    ):
        warnings.append("Issue 助手已开启但未配置通知 UMO，报错分析结果将无法通知你。")
    if (
        _truthy_flag(config, "optimize_image_history_context")
        and _truthy_flag(config, "image_history_caption_enabled")
        and not _nonempty_text(config, "image_history_caption_provider_id")
    ):
        warnings.append("后台并发图片转述已开启但未选择视觉模型：继续使用原图片占位符。")
    if _truthy_flag(config, "optimize_group_chat_context") and not _nonempty_text(
        config, "group_chat_context_compress_provider_id"
    ):
        warnings.append(
            "群聊上下文优化已开启但未配置压缩模型：不做相关性筛选，保留最多 20 条初始原文；支持本地 Runner 交接时补充可确认新增。"
        )
    if _truthy_flag(config, "output_length_limit_enabled") and not _nonempty_text(
        config, "output_length_limit_provider_id"
    ):
        warnings.append("输出字数限制已开启但未配置清洗模型：超长回复将直接硬截断。")
    if _truthy_flag(config, "hide_tool_call_preamble") and not (
        _truthy_flag(config, "hide_tool_call_preamble_all_groups")
        or _truthy_flag(config, "hide_tool_call_preamble_all_private")
        or _list_count(config, "hide_tool_call_preamble_umos")
    ):
        warnings.append(
            "隐藏工具过场白已开启但三个范围都未设置：不会影响任何会话。"
        )
    return warnings


def build_state(
    config: Mapping[str, Any],
    version: Any = "unknown",
    context: Any = None,
    capabilities: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """生成页面完整状态。config 为 AstrBot 注入的共享配置对象或其映射。

    version 由调用方从正式插件元数据读取后传入；本模块不自行探测工作目录。
    非空字符串以外的值一律降级为 "unknown"，绝不猜测版本。
    context 用于读取模型/人格可选项；缺失时对应选项为空列表。
    capabilities 提供「配置已开启」之外的宿主能力与真实安装状态，
    缺失时对应功能不输出 capability 字段。
    """
    # 延迟导入避免循环依赖：dashboard_settings 复用本模块的锁与警告逻辑。
    from .dashboard_settings import build_feature_settings, settings_for_feature

    features: list[dict[str, Any]] = []
    for feature in FEATURES:
        key = feature["key"]
        entry = dict(feature)
        entry["enabled"] = _truthy_flag(config, key)
        entry["details"] = _build_details(key, config)
        if settings_for_feature(key):
            entry["settings"] = build_feature_settings(config, key, context)
        if capabilities and key in capabilities:
            entry["capability"] = dict(capabilities[key])
        features.append(entry)
    normalized = version.strip() if isinstance(version, str) else ""
    return {
        "version": normalized or "unknown",
        "features": features,
        "warnings": _build_warnings(config),
    }


def validate_switch(key: Any, value: Any) -> None:
    """校验一次开关修改，拒绝未知配置名与错误类型。"""
    if not isinstance(key, str) or key not in _FEATURE_BY_KEY:
        raise ValueError("未知的配置开关")
    if type(value) is not bool:
        raise ValueError("开关值必须是布尔类型")


async def _save_shared_config(shared_config: Any) -> bool:
    save_async = getattr(shared_config, "save_config_async", None)
    if callable(save_async):
        result = await save_async()
        return result is not False
    save_sync = getattr(shared_config, "save_config", None)
    if callable(save_sync):
        result = await asyncio.to_thread(save_sync)
        return result is not False
    raise RuntimeError("当前配置对象不支持持久化保存")


async def _acquire_switch_lock() -> None:
    acquire_task = asyncio.create_task(asyncio.to_thread(_switch_lock.acquire))
    try:
        await asyncio.shield(acquire_task)
    except asyncio.CancelledError:
        # to_thread 不能被强制停止；等它真正取得锁后立即释放，避免永久占锁。
        await asyncio.shield(acquire_task)
        _switch_lock.release()
        raise


def _restore_runtime_value(runtime: Any, key: str, value: bool) -> None:
    """尽力恢复 Runtime；兼容更新方法在赋值后抛错的第三方测试桩。"""
    try:
        runtime.update_dashboard_switch(key, value)
        return
    except Exception:
        config = getattr(runtime, "config", None)
        if isinstance(config, dict):
            config[key] = value


async def _apply_switch_transaction(
    shared_config: Any,
    runtime: Any,
    key: str,
    value: bool,
) -> dict[str, Any]:
    await _acquire_switch_lock()
    try:
        old_shared_value = shared_config.get(key, False)
        old_runtime_value = bool(
            getattr(runtime, "config", {}).get(key, old_shared_value)
        )

        shared_config[key] = value
        try:
            # 先同步不会 await 的 Runtime，再落盘。这样 Runtime 若拒绝修改，
            # 磁盘尚未变化，不需要进行第二次补偿写入。
            runtime.update_dashboard_switch(key, value)
        except BaseException:
            shared_config[key] = old_shared_value
            _restore_runtime_value(runtime, key, old_runtime_value)
            raise

        try:
            committed = await _save_shared_config(shared_config)
        except BaseException as original:
            # 只回滚仍由本次操作持有的值，避免覆盖原配置页刚写入的新值。
            needs_persisted_rollback = shared_config.get(key) == value
            if needs_persisted_rollback:
                shared_config[key] = old_shared_value
            canonical = bool(shared_config.get(key, old_runtime_value))
            _restore_runtime_value(runtime, key, canonical)
            if needs_persisted_rollback:
                try:
                    await _save_shared_config(shared_config)
                except BaseException as rollback:
                    raise DashboardSwitchRollbackError(
                        original,
                        rollback,
                    ) from original
            raise

        # AstrBotConfig 会在较新的配置快照已经提交时返回 False。此时不把旧
        # 快照强行写回，而是采用共享配置中的最新权威值并同步 Runtime/UI。
        canonical_value = bool(shared_config.get(key, value))
        _restore_runtime_value(runtime, key, canonical_value)
        return {
            "key": key,
            "value": canonical_value,
            "superseded": not committed,
            "feature": {
                "key": key,
                "enabled": canonical_value,
                "details": _build_details(key, shared_config),
            },
            "warnings": _build_warnings(shared_config),
        }
    finally:
        _switch_lock.release()


def _track_switch_task(task: asyncio.Task) -> None:
    with _pending_switch_tasks_lock:
        _pending_switch_tasks.add(task)

    def done(completed: asyncio.Task) -> None:
        with _pending_switch_tasks_lock:
            _pending_switch_tasks.discard(completed)
        try:
            completed.exception()
        except (asyncio.CancelledError, Exception):
            pass

    task.add_done_callback(done)


async def apply_switch(
    shared_config: Any,
    runtime: Any,
    key: Any,
    value: Any,
) -> dict[str, Any]:
    """校验、写入、持久化并同步 Runtime；任何失败都会回滚到原状态。

    每次只修改用户操作的这一个主开关，绝不触碰其他配置。
    """
    validate_switch(key, value)
    assert isinstance(key, str)
    assert isinstance(value, bool)

    # shield 只隔离调用者取消；底层交易会继续持有强引用并完成提交或回滚，
    # 不会停在“共享配置已改、Runtime 尚未改”的半完成状态。
    task = asyncio.create_task(
        _apply_switch_transaction(shared_config, runtime, key, value)
    )
    _track_switch_task(task)
    return await asyncio.shield(task)
