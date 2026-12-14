# ruff: noqa: E402  # 先按环境探测真实宿主，再导入对应实现
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ASTRBOT_SOURCE = os.environ.get("ASTRBOT_SOURCE_PATH")
if not ASTRBOT_SOURCE or not Path(ASTRBOT_SOURCE).is_dir():
    pytest.skip("需要 ASTRBOT_SOURCE_PATH 指向 AstrBot 源码", allow_module_level=True)

from astrbot.core.agent.hooks import BaseAgentRunHooks
from astrbot.core.agent.message import Message
from astrbot.core.agent import message as agent_message

dump_messages = getattr(agent_message, "dump_messages", None) or agent_message.dump_messages_with_checkpoints
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
if not callable(getattr(ToolLoopAgentRunner, "_recorded_responses", None)):
    pytest.skip("旧宿主没有事件模型视图入口", allow_module_level=True)

from astrbot.core.astr_agent_runtime import history
from astrbot.core.db.po import Conversation
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.provider.entities import LLMResponse, ProviderRequest
from astrbot.core.provider.provider import Provider

from astrna.modules.group_chat_context_optimizer import create_temp_text_part
from astrna.modules.image_history_context import ImageHistoryContextModule
from astrna.modules.model_history_view import ModelHistoryViewModule


BASE64_IMAGE = "data:image/png;base64," + "a" * 64


class Logger:
    def debug(self, *args):
        pass

    def warning(self, message, *args):
        raise AssertionError(message % args)


class RecordingProvider(Provider):
    def __init__(self, *, image):
        super().__init__({"id": "offline", "modalities": ["text", "image"] if image else ["text"]}, {})
        self.set_model("offline")
        self.inputs = []

    def get_current_key(self):
        return ""

    def set_key(self, key):
        raise AssertionError("合成 Provider 不接受密钥")

    async def get_models(self):
        return [self.get_model()]

    async def text_chat(self, **kwargs):
        contexts = kwargs["contexts"]
        self.inputs.append(
            dump_messages(contexts, include_temporary=True)
            if contexts and isinstance(contexts[0], Message)
            else contexts
        )
        return LLMResponse(role="assistant", completion_text="REPLY")


class CaptionProvider:
    async def text_chat(self, **kwargs):
        return LLMResponse(role="assistant", completion_text="CAPTION")


@pytest.mark.parametrize("shape", ["delegated", "explicit_system", "inserted"])
def test_real_view_protects_unproven_messages(shape):
    async def scenario():
        provider = RecordingProvider(image=True)
        view = ModelHistoryViewModule(
            logger=Logger(), config=lambda: {"optimize_image_history_context": True},
        )
        old_image = {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": BASE64_IMAGE}},
        ]}
        old_reply = {"role": "assistant", "content": "OLD_ANSWER"}
        history = [old_image, old_reply]
        if shape == "explicit_system":
            history.insert(0, {"role": "system", "content": "explicit"})
        if shape == "delegated":
            history.extend([{"role": "user", "content": "current"}, old_image])
        req = ProviderRequest(
            contexts=history, prompt=None if shape == "delegated" else "current",
            image_urls=[BASE64_IMAGE] if shape == "explicit_system" else [],
        )
        runner = ToolLoopAgentRunner()
        assert view.install()
        try:
            await runner.reset(
                provider, req, ContextWrapper(context=SimpleNamespace()),
                object(), BaseAgentRunHooks(), max_context_tokens=0,
            )
            if shape == "inserted":
                runner.run_context.messages.insert(-1, Message.model_validate(old_image))
            async for _ in runner.step():
                pass
            sent = provider.inputs[0]
            if shape == "delegated":
                assert BASE64_IMAGE in str(sent[-1])
            elif shape == "explicit_system":
                assert BASE64_IMAGE in str(sent[-1])
                assert "[历史图片" in str(sent[1])
            elif shape == "inserted":
                assert BASE64_IMAGE in str(sent[-2])
        finally:
            view.terminate()

    asyncio.run(scenario())


def test_model_view_preserves_native_budget_and_history(tmp_path):
    from astrbot.core.agent.conversation_events import ConversationEventWriter

    async def scenario():
        db = SQLiteDatabase(str(tmp_path / "budget.sqlite3"))
        await db.initialize()
        enabled = False
        view = ModelHistoryViewModule(
            logger=Logger(), config=lambda: {"optimize_image_history_context": enabled},
        )
        assert view.install()
        try:
            store = db.conversation_store
            results = []
            for enabled in (False, True):
                metadata = await store.create(umo="local:GroupMessage:budget", platform_id="local")
                cid = metadata.conversation_id
                old = [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": BASE64_IMAGE}}]},
                    {"role": "assistant", "content": "OLD_ANSWER"},
                ]
                await store.append(cid, [], history=old)
                stored = await store.read(cid)
                provider = RecordingProvider(image=True)
                runner = ToolLoopAgentRunner()
                writer = ConversationEventWriter(store, stored, link_display=False)
                await writer.start_turn({"kind": "agent"})
                req = ProviderRequest(
                    contexts=stored.messages, prompt="current",
                    conversation=Conversation(platform_id="local", user_id=metadata.umo, cid=cid),
                )
                await runner.reset(
                    provider, req, ContextWrapper(context=SimpleNamespace()), object(), BaseAgentRunHooks(),
                    max_context_tokens=350, conversation_event_sink=writer.consume,
                )
                manager = runner.request_context_manager
                estimated = manager.token_counter.count_tokens(runner.run_context.messages)
                async for _ in runner.step():
                    pass
                await history.save_agent_history(
                    req=req, llm_response=runner.final_llm_resp, all_messages=runner.run_context.messages,
                    runner_stats=runner.stats, commit=None, writer=writer,
                )
                await writer.finish_turn("completed")
                results.append((estimated, manager.revision, provider.inputs[0], (await store.read(cid)).messages))
        finally:
            view.terminate()
            await db.engine.dispose()
        assert results[0][0] > 350 and results[0][1] > 0
        assert "OLD_ANSWER" not in str(results[0][3])
        assert results[1] == results[0]

    asyncio.run(scenario())


@pytest.mark.parametrize("supports_image", [True, False])
def test_real_view_store_group_background_and_caption_restart(tmp_path, supports_image):
    async def scenario():
        path = tmp_path / "view.sqlite3"
        db = SQLiteDatabase(str(path))
        await db.initialize()
        provider = RecordingProvider(image=supports_image)
        view = ModelHistoryViewModule(
            logger=Logger(),
            config=lambda: {
                "optimize_tool_history_context": True,
                "optimize_image_history_context": True,
                "optimize_group_chat_context": True,
            },
        )
        images = ImageHistoryContextModule(logger=Logger())
        assert view.install()
        try:
            store = db.conversation_store
            metadata = await store.create(umo="local:GroupMessage:view", platform_id="local")
            cid = metadata.conversation_id
            conversation = Conversation(platform_id="local", user_id=metadata.umo, cid=cid)
            from astrbot.core.agent.conversation_events import ConversationEventWriter

            writer = ConversationEventWriter(store, await store.read(cid), link_display=False)
            await writer.start_turn({"kind": "agent"}, event_id="view-turn")
            request = ProviderRequest(
                prompt="current", image_urls=[BASE64_IMAGE], conversation=conversation,
                contexts=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": BASE64_IMAGE}}]}],
            )
            event = SimpleNamespace(
                unified_msg_origin=metadata.umo, platform_name="local",
                get_platform_name=lambda: "local", get_extra=lambda *_: None,
                is_stopped=lambda: False,
            )
            context = SimpleNamespace(
                get_provider_by_id=lambda _: CaptionProvider(),
                get_config=lambda umo=None: {"provider_settings": {}},
            )
            images.configure_caption(True)
            assert images.start_caption(
                context=context, event=event, req=request,
                config={
                    "optimize_image_history_context": True,
                    "image_history_caption_enabled": True,
                    "image_history_caption_provider_id": "caption",
                },
            )
            runner = ToolLoopAgentRunner()
            await runner.reset(
                provider, request, ContextWrapper(context=SimpleNamespace(event=event)),
                object(), BaseAgentRunHooks(), conversation_event_sink=writer.consume,
            )
            runner_state = view.state_for_runner(runner)
            assert runner_state.anchor is runner.run_context.messages[-1]
            runner_state.group_state = SimpleNamespace(
                frozen_part=create_temp_text_part("LATE_GROUP"), channel=SimpleNamespace(active=True),
            )
            async for _ in runner.step():
                pass
            assert not [event for event in await store.events(cid, event_type="context.rebased")]
            pending = request._astrna_image_history_caption_pending
            assert pending.target_message is runner_state.anchor
            assert await pending.task == "CAPTION"
            assert images.install()
            assert images._agent_history_module is history
            assert history.save_agent_history is type(images)._agent_history_wrapper
            await history.save_agent_history(
                req=request, llm_response=runner.final_llm_resp,
                all_messages=runner.run_context.messages, runner_stats=runner.stats,
                commit=None, writer=writer,
            )
            await writer.finish_turn("completed")

            model_input = provider.inputs[0]
            assert model_input[0]["content"][0]["text"].startswith("[历史图片")
            assert "LATE_GROUP" in str(model_input[-1]["content"])
            projected = (await store.read(cid)).messages
            assert BASE64_IMAGE in str(projected)
            assert "CAPTION" in str(projected)
            assert "LATE_GROUP" not in str(projected)
            rebases = await store.events(cid, event_type="context.rebased")
            assert len(rebases) == 1
            assert rebases[0].payload["reason"] == "legacy_replace"

            second = ToolLoopAgentRunner()
            request2 = ProviderRequest(
                prompt="next", contexts=(await store.read(cid)).messages,
                conversation=conversation,
            )
            await second.reset(
                provider, request2, ContextWrapper(context=SimpleNamespace(event=event)),
                object(), BaseAgentRunHooks(),
            )
            async for _ in second.step():
                pass
            next_input = provider.inputs[-1]
            assert "CAPTION" in str(next_input)
            assert BASE64_IMAGE not in str(next_input)
            assert "LATE_GROUP" not in str(next_input)
        finally:
            images.terminate()
            view.terminate()
            await db.engine.dispose()

        reopened = SQLiteDatabase(str(path))
        await reopened.initialize()
        try:
            messages = (await reopened.conversation_store.read(cid)).messages
            assert "CAPTION" in str(messages)
            assert "LATE_GROUP" not in str(messages)
        finally:
            await reopened.engine.dispose()

    asyncio.run(scenario())
