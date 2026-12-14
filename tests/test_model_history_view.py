from __future__ import annotations

import asyncio
import copy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from astrna.modules.image_history_context import IMAGE_HISTORY_PLACEHOLDER
from astrna.modules.tool_history_context import TOOL_HISTORY_PLACEHOLDER


BASE64_IMAGE = "data:image/png;base64," + "a" * 64


class Logger:
    def debug(self, *args):
        pass

    def warning(self, *args):
        pass


class Runner:
    MAX_STEPS_REACHED_PROMPT = "synthetic-max-steps"
    USER_INTERRUPTION_MESSAGE = "synthetic-interruption"

    def __init__(self):
        self.provider = SimpleNamespace(provider_config={})
        self.inputs = []

    async def reset(self, provider, request, **_kwargs):
        self.req = request
        self.run_context = SimpleNamespace(
            messages=[*request.contexts, request.current_user]
        )
        if request.system_prompt:
            self.run_context.messages.insert(
                0, SimpleNamespace(role="system", content=request.system_prompt)
            )

    async def _recorded_responses(self, payload, *, contexts, streaming):
        self.inputs.append(contexts)
        yield SimpleNamespace(role="assistant")


def install_view(monkeypatch, *, config):
    module = ModuleType("astrbot.core.agent.runners.tool_loop_agent_runner")
    module.ToolLoopAgentRunner = Runner
    monkeypatch.setitem(sys.modules, module.__name__, module)
    from astrna.modules.model_history_view import ModelHistoryViewModule

    view = ModelHistoryViewModule(logger=Logger(), config=lambda: config)
    assert view.install()
    return view


def tool_call(call_id):
    return {"id": call_id, "type": "function", "function": {"name": "probe", "arguments": "{}"}}


def test_old_history_is_projected_without_touching_current_turn(monkeypatch):
    async def scenario():
        view = install_view(
            monkeypatch,
            config={"optimize_tool_history_context": True, "optimize_image_history_context": True},
        )
        try:
            old = [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": BASE64_IMAGE}}]},
                {"role": "assistant", "content": None, "tool_calls": [tool_call("old")]},
                {"role": "tool", "tool_call_id": "old", "content": "OLD-RAW"},
                {"role": "assistant", "content": "old answer"},
            ]
            current = SimpleNamespace(
                role="user",
                content=[{"type": "image_url", "image_url": {"url": BASE64_IMAGE}}],
            )
            request = SimpleNamespace(
                contexts=copy.deepcopy(old), current_user=current, prompt="current",
                system_prompt="system", image_urls=[], audio_urls=[], extra_user_content_parts=[],
            )
            runner = Runner()
            await runner.reset(runner.provider, request)
            current_tool = {"role": "tool", "tool_call_id": "new", "content": "NEW-RAW"}
            runner.run_context.messages.extend([
                {"role": "assistant", "content": None, "tool_calls": [tool_call("new")]},
                current_tool,
                {"role": "assistant", "content": "new answer"},
            ])
            async for _ in runner._recorded_responses({}, contexts=runner.run_context.messages, streaming=False):
                pass

            projected = runner.inputs[0]
            assert projected[3]["content"] == TOOL_HISTORY_PLACEHOLDER
            assert projected[1]["content"][0]["text"] == IMAGE_HISTORY_PLACEHOLDER
            assert current_tool["content"] == "NEW-RAW"
            assert projected[-2] is current_tool
            assert request.contexts[2]["content"] == "OLD-RAW"
            assert request.current_user.content[0]["type"] == "image_url"
            assert runner.run_context.messages[3]["content"] == "OLD-RAW"
        finally:
            view.terminate()

    asyncio.run(scenario())


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("target", [False, True])
def test_deepseek_cleans_only_proven_old_reasoning_on_outbound_paths(monkeypatch, legacy, target):
    from astrna.modules.deepseek_v4_400 import DeepSeekV4400Module

    class Message(SimpleNamespace):
        def model_dump(self):
            return vars(self).copy()

    class Legacy(Runner):
        _recorded_responses = None

        def _sanitize_contexts_for_provider(self, contexts):
            return contexts

    class Native(Runner):
        def _build_tool_requery_context(self, _):
            return [*(message.model_dump() for message in self.run_context.messages), {"role": "user", "content": "tool params"}]

    module = ModuleType("astrbot.core.agent.runners.tool_loop_agent_runner")
    module.ToolLoopAgentRunner = Legacy if legacy else Native
    monkeypatch.setitem(sys.modules, module.__name__, module)
    from astrna.modules.model_history_view import ModelHistoryViewModule

    monkeypatch.setattr(DeepSeekV4400Module, "_provider_cls", SimpleNamespace)
    monkeypatch.setattr(DeepSeekV4400Module, "_active_module", DeepSeekV4400Module(logger=Logger()))
    async def scenario():
        old = Message(role="assistant", content=None, reasoning_content="old reasoning")
        current = Message(role="user", content="current")
        now = Message(role="assistant", content=None, reasoning_content="current reasoning")
        runner = module.ToolLoopAgentRunner()
        model = "deepseek-v4-flash" if target else "gpt-5"
        runner.provider.get_model = lambda: model
        request = SimpleNamespace(contexts=[old], prompt="current", current_user=current,
                                  system_prompt="", model=model)
        view = ModelHistoryViewModule(logger=Logger(), config=lambda: {"fix_deepseek_v4_400": True})
        assert view.install()
        try:
            await runner.reset(runner.provider, request)
            runner.run_context.messages.append(now)
            if legacy:
                sent = runner._sanitize_contexts_for_provider(runner.run_context.messages)
                assert now in sent
                assert (old in sent) is not target
            else:
                sent = runner._build_tool_requery_context(["probe"])
                assert now.model_dump() in sent
                assert (old.model_dump() in sent) is not target
            assert runner.run_context.messages == [old, current, now]
        finally:
            view.terminate()

    asyncio.run(scenario())


def test_unrelated_or_synthetic_context_is_not_optimized(monkeypatch):
    async def scenario():
        view = install_view(monkeypatch, config={"optimize_tool_history_context": True})
        try:
            current = SimpleNamespace(role="user", content="current")
            request = SimpleNamespace(
                contexts=[], current_user=current, prompt="current", system_prompt="",
                image_urls=[], audio_urls=[], extra_user_content_parts=[],
            )
            runner = Runner()
            await runner.reset(runner.provider, request)
            unrelated = [
                {"role": "assistant", "content": None, "tool_calls": [tool_call("external")]},
                {"role": "tool", "tool_call_id": "external", "content": "KEEP"},
                {"role": "assistant", "content": "consumed"},
            ]
            async for _ in runner._recorded_responses({}, contexts=unrelated, streaming=False):
                pass
            assert runner.inputs[0] is unrelated
            assert unrelated[1]["content"] == "KEEP"
        finally:
            view.terminate()

    asyncio.run(scenario())
