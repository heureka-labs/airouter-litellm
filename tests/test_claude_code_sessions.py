"""Claude Code sessions: detection, per-session memory, calls only at decision points, shadow and routed paths."""

import asyncio
import copy
import json

import httpx
import pytest

import airouter_litellm as ar
from test_airouter_litellm import MASTER, real_router

CATALOG = {"data": [{"id": "claude-opus-5-5"}, {"id": "claude-sonnet-5-5"}, {"id": "claude-haiku-5-5"},
                    {"id": "gpt-6.1-sol"}]}

MODEL_LIST = [
    {"model_name": "claude-opus-5-5", "litellm_params": {"model": "anthropic/claude-opus-5-5"}, "model_info": {}},
    {"model_name": "claude-sonnet-5-5", "litellm_params": {"model": "anthropic/claude-sonnet-5-5"}, "model_info": {}},
    {"model_name": "claude-haiku-5-5", "litellm_params": {"model": "anthropic/claude-haiku-5-5"}, "model_info": {}},
    {"model_name": "gpt-sol", "litellm_params": {"model": "openai/gpt-6.1-sol"}, "model_info": {}},
    {"model_name": "claude-code-auto", "litellm_params": {"model": "anthropic/claude-sonnet-5-5"},
     "model_info": {"airouter": {"models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]}}},
]

UA = "claude-cli/2.1.283 (external, sdk-cli)"


class FakeSessionRouter:
    """The AI Router's session rules in miniature; records every /v1/select body."""

    def __init__(self, model="claude-opus-5-5", effort="high", prompt_effort="medium"):
        self.model, self.effort, self.prompt_effort = model, effort, prompt_effort
        self.select_bodies, self.report_bodies = [], []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=CATALOG)
        if request.url.path == "/v1/usage-reports":
            self.report_bodies.append(json.loads(request.content))
            return httpx.Response(202, json={"accepted": 1, "duplicate": 0, "rejected": []})
        body = json.loads(request.content)
        self.select_bodies.append(body)
        session = body.get("session")
        decision_id = f"d-{len(self.select_bodies)}"
        if session is None:
            return httpx.Response(200, json={"decision_id": decision_id,
                                             "candidates": [{"model": "gpt-6.1-sol", "effort": None}]})
        current = session.get("current")
        expired = session.get("cache_age_seconds", 0) > session.get("cache_ttl_seconds", 300)
        if current is None or session.get("context_compacted") or expired:
            action, model, effort = "model", self.model, self.effort
        elif session.get("new_prompt"):
            action, model, effort = "effort", current["model"], self.prompt_effort
        else:
            return httpx.Response(200, json={"decision_id": None, "candidates": [current],
                                             "session": {"action": "keep", "reason": "same_prompt", **current}})
        return httpx.Response(200, json={
            "decision_id": decision_id, "candidates": [{"model": model, "effort": effort}],
            "session": {"action": action, "reason": "rule", "model": model, "effort": effort},
        })


class FakeCache:
    """LiteLLM's DualCache as the hook sees it; values round-trip through JSON like Redis."""

    def __init__(self):
        self.values, self.ttls = {}, {}

    async def async_get_cache(self, key, **kwargs):
        return json.loads(self.values[key]) if key in self.values else None

    async def async_set_cache(self, key, value, **kwargs):
        self.values[key] = json.dumps(value)
        self.ttls[key] = kwargs.get("ttl")


def make(monkeypatch, shadow="*", fake=None):
    fake = fake or FakeSessionRouter()
    cb = ar.AiRouterSelection(
        settings=ar.Settings(api_key="test", base_url="https://airouter.test",
                             shadow_models=frozenset(shadow.split(",")) if shadow else frozenset()),
        transport=httpx.MockTransport(fake.handler),
    )
    router = real_router(MODEL_LIST)
    monkeypatch.setattr(ar.AiRouterSelection, "_proxy_router", staticmethod(lambda: router))
    return cb, fake


def cc(model="claude-sonnet-5-5", call_id="c-1", prompt="p-1", session="s-1", request_class="main", text="fix it",
       headers=None, **extra):
    hints = {"user-agent": UA, "x-claude-code-session-id": session, "x-claude-code-request-class": request_class}
    if prompt:
        hints["x-claude-code-prompt-id"] = prompt
    hints.update(headers or {})
    data = {"model": model, "litellm_call_id": call_id, "max_tokens": 32000,
            "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": text}],
            "proxy_server_request": {"headers": {k: v for k, v in hints.items() if v is not None}}}
    data.update(extra)
    return data


def success(call_id="c-1", group="claude-sonnet-5-5", metadata=None):
    return {"litellm_call_id": call_id, "litellm_params": {"metadata": {}, "litellm_metadata": metadata or {}},
            "standard_logging_object": {
                "model_group": group, "prompt_tokens": 50_000, "completion_tokens": 300, "response_time": 2.0,
                "metadata": {"usage_object": {"cache_read_input_tokens": 48_000, "cache_creation_input_tokens": 1_500}},
            }}


async def run(cb, cache, data):
    before = copy.deepcopy(data)
    returned = await cb.async_pre_call_hook(MASTER, cache, data, "anthropic_messages")
    await settle(cb)
    return before, returned


async def settle(cb):
    tasks = list(cb._session_tasks.values()) + [o.task for o in cb._observations.values()]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(0)


def sessions(fake):
    return [body["session"] for body in fake.select_bodies]


# -- detection


def test_claude_code_is_recognised_by_user_agent_or_hint_headers():
    by_agent = ar.claude_code_request({"proxy_server_request": {"headers": {"User-Agent": UA}}})
    assert by_agent == ar.SessionRequest(harness="claude-code")
    by_hint = ar.claude_code_request({"proxy_server_request": {"headers": {
        "x-claude-code-session-id": "s", "x-claude-code-request-class": "subagent", "x-claude-code-agent-id": "a",
        "x-claude-code-agent-type": "Explore", "x-claude-code-compaction": "bogus"}}})
    assert (by_hint.session_id, by_hint.request_class, by_hint.agent_type, by_hint.compaction) == (
        "s", "subagent", "Explore", None)
    assert by_hint.is_agent


@pytest.mark.parametrize("headers", [{}, {"user-agent": "anthropic-python/1.2"}, {"user-agent": "OpenAI/Python 2.1"}])
def test_other_clients_are_not_claude_code_whatever_their_format(headers):
    assert ar.claude_code_request({"proxy_server_request": {"headers": headers}, "system": "x",
                                   "messages": [{"role": "user", "content": "hi"}]}) is None


async def test_anthropic_format_request_of_another_client_is_not_restricted_to_anthropic(monkeypatch):
    """The request format never restricts providers: no session, no provider scope, on both paths."""
    cb, fake = make(monkeypatch)
    data = cc(model="claude-sonnet-5-5", system="be brief")
    data["proxy_server_request"] = {"headers": {"user-agent": "anthropic-python/1.2"}}
    before, returned = await run(cb, FakeCache(), data)
    assert returned == before
    routed = cc(model="claude-code-auto", call_id="c-2")
    routed["proxy_server_request"] = {"headers": {"user-agent": "anthropic-python/1.2"}}
    await cb.async_pre_call_hook(MASTER, FakeCache(), routed, "anthropic_messages")
    shadow_body, routed_body = fake.select_bodies
    assert "session" not in shadow_body and "providers" not in shadow_body and shadow_body["shadow"] is True
    assert "session" not in routed_body and "providers" not in routed_body
    assert "gpt-6.1-sol" not in routed_body["models"]  # only the virtual model's own candidates, not a format rule
    assert routed["model"] == "claude-code-auto"  # the fake picked a model outside the candidates: default stays


def test_cache_ttl_follows_the_requests_cache_breakpoints():
    assert ar.cache_ttl_seconds({"messages": [{"role": "user", "content": "x"}]}) == 300
    assert ar.cache_ttl_seconds({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral",
                                                                                         "ttl": "1h"}}]}) == 3600


# -- shadow mode: the full context goes out, nothing on the request changes


async def test_session_start_sends_the_full_context_and_changes_nothing(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    before, returned = await run(cb, cache, cc())
    assert returned == before
    [body] = fake.select_bodies
    assert body["shadow"] is True and body["model"] == "claude-sonnet-5-5" and body["max_tokens"] == 32000
    assert body["session"] == {"harness": "claude-code", "id": "s-1", "request_class": "main", "new_prompt": True,
                               "prompt_id": "p-1", "cache_ttl_seconds": 300.0}
    memory = json.loads(cache.values["airouter:session:s-1"])
    assert (memory["model"], memory["effort"], memory["decision_id"], memory["prompt_id"]) == (
        "claude-opus-5-5", "high", "d-1", "p-1")
    assert memory["requested_model"] == "claude-sonnet-5-5" and cache.ttls["airouter:session:s-1"] == 86_400


async def test_new_prompt_asks_with_the_sessions_current_model(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    await run(cb, cache, cc(call_id="c-2", prompt="p-2"))
    second = sessions(fake)[1]
    assert second["new_prompt"] is True and second["current"] == {"model": "claude-opus-5-5", "effort": "high"}
    assert 0 <= second["cache_age_seconds"] < 5
    assert json.loads(cache.values["airouter:session:s-1"])["effort"] == "medium"


async def test_tool_follow_up_uses_the_memory_without_a_call_and_reports_under_the_last_decision(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    before, returned = await run(cb, cache, cc(call_id="c-2"))  # same prompt id: a tool follow-up
    assert returned == before and len(fake.select_bodies) == 1
    await cb.async_log_success_event(success("c-2"), None, None, None)
    await settle(cb)
    await cb.flush()
    [report] = fake.report_bodies[0]["reports"]
    assert report["decision_id"] == "d-1" and report["model"] == "claude-sonnet-5-5" and report["effort"] == "high"
    assert (report["input_tokens"], report["cache_read_input_tokens"], report["cache_creation_input_tokens"]) == (
        50_000, 48_000, 1_500)


async def test_follow_up_before_the_first_decision_shares_it(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await cb.async_pre_call_hook(MASTER, cache, cc(), "anthropic_messages")
    await cb.async_pre_call_hook(MASTER, cache, cc(call_id="c-2"), "anthropic_messages")
    await settle(cb)
    assert len(fake.select_bodies) == 1
    await cb.async_log_success_event(success("c-2"), None, None, None)
    await settle(cb)
    await cb.flush()
    assert fake.report_bodies[0]["reports"][0]["decision_id"] == "d-1"


async def test_subagent_asks_once_then_keeps_its_own_model(monkeypatch):
    cb, fake = make(monkeypatch, fake=FakeSessionRouter(model="claude-haiku-5-5", effort="low"))
    cache = FakeCache()
    explore = {"x-claude-code-agent-id": "a-1", "x-claude-code-agent-type": "Explore",
               "x-claude-code-parent-agent-id": None}
    await run(cb, cache, cc())
    await run(cb, cache, cc(call_id="c-2", request_class="subagent", headers=explore))
    await run(cb, cache, cc(call_id="c-3", request_class="subagent", headers=explore))
    assert len(fake.select_bodies) == 2
    agent = sessions(fake)[1]
    assert (agent["request_class"], agent["agent_id"], agent["agent_type"]) == ("subagent", "a-1", "Explore")
    assert "current" not in agent  # an agent's first request: its own model decision
    memory = json.loads(cache.values["airouter:session:s-1:agent:a-1"])
    assert (memory["model"], memory["effort"]) == ("claude-haiku-5-5", "low")


async def test_fork_keeps_the_sessions_model_without_a_call(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    before, returned = await run(cb, cache, cc(call_id="c-2", request_class="subagent", headers={
        "x-claude-code-agent-id": "f-1", "x-claude-code-agent-type": "fork"}))
    assert returned == before and len(fake.select_bodies) == 1
    assert json.loads(cache.values["airouter:session:s-1:agent:f-1"])["model"] == "claude-opus-5-5"


async def test_compaction_keeps_and_the_next_main_request_counts_as_after_compaction(monkeypatch):
    """Claude Code does not always mark the first request after a compaction (headless --resume)."""
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    await run(cb, cache, cc(call_id="c-2", prompt=None, request_class="compaction",
                            headers={"x-claude-code-compaction": "manual"}))
    assert len(fake.select_bodies) == 1  # the compaction request itself keeps the session model
    await run(cb, cache, cc(call_id="c-3", prompt="p-2"))  # no x-claude-code-context-compacted header
    after = sessions(fake)[1]
    assert after["context_compacted"] == "manual" and after["current"]["model"] == "claude-opus-5-5"
    await run(cb, cache, cc(call_id="c-4", prompt="p-2"))  # only the first one after it
    assert len(fake.select_bodies) == 2


async def test_context_compacted_header_is_passed_on(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    await run(cb, cache, cc(call_id="c-2", headers={"x-claude-code-context-compacted": "auto"}))
    assert sessions(fake)[1]["context_compacted"] == "auto"


@pytest.mark.parametrize("ttl, asks", [(None, True), ("1h", False)])
async def test_expired_cache_asks_again(monkeypatch, ttl, asks):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    memory = json.loads(cache.values["airouter:session:s-1"])
    memory["last_at"] -= 400  # idle for 400 s: past the 5 minute cache, within the 1 hour one
    cache.values["airouter:session:s-1"] = json.dumps(memory)
    system = [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}}]
    await run(cb, cache, cc(call_id="c-2", system=system))
    assert (len(fake.select_bodies) == 2) is asks
    if asks:
        assert sessions(fake)[1]["cache_age_seconds"] > 300


async def test_auxiliary_request_is_untouched_without_a_call(monkeypatch):
    cb, fake = make(monkeypatch)
    cache = FakeCache()
    await run(cb, cache, cc())
    for model, call_id in (("claude-haiku-5-5", "c-2"), ("claude-code-auto", "c-3")):  # shadow and routed alike
        before, returned = await run(cb, cache, cc(model=model, call_id=call_id, request_class="auxiliary"))
        assert returned == before
    assert len(fake.select_bodies) == 1 and "c-2" not in cb._observations


async def test_claude_code_without_session_id_is_left_alone(monkeypatch, caplog):
    cb, fake = make(monkeypatch)
    data = cc()
    data["proxy_server_request"] = {"headers": {"user-agent": UA}}
    before, returned = await run(cb, FakeCache(), data)
    assert returned == before and fake.select_bodies == []
    assert "CLAUDE_CODE_GATEWAY_HINT_HEADERS" in caplog.text


async def test_memory_without_a_litellm_cache_is_process_local(monkeypatch):
    cb, fake = make(monkeypatch)
    await run(cb, None, cc())
    await run(cb, None, cc(call_id="c-2"))
    assert len(fake.select_bodies) == 1


async def test_unobserved_group_is_not_touched(monkeypatch):
    cb, fake = make(monkeypatch, shadow="claude-opus-5-5")
    before, returned = await run(cb, FakeCache(), cc())
    assert returned == before and fake.select_bodies == []


# -- routing: a virtual model applies the session's model and effort to every request


async def test_routed_session_applies_model_and_effort_and_keeps_them_on_follow_ups(monkeypatch):
    cb, fake = make(monkeypatch, shadow="")
    cache = FakeCache()
    first = cc(model="claude-code-auto")
    await cb.async_pre_call_hook(MASTER, cache, first, "anthropic_messages")
    [body] = fake.select_bodies
    assert "shadow" not in body and body["model"] == "claude-sonnet-5-5"
    assert body["models"] == ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    assert body["session"]["harness"] == "claude-code" and "providers" not in body["session"]
    assert first["model"] == "claude-opus-5-5" and first["output_config"] == {"effort": "high"}
    assert first["litellm_metadata"]["airouter_decision_id"] == "d-1"

    follow_up = cc(model="claude-code-auto", call_id="c-2", output_config={"effort": "low"})
    await cb.async_pre_call_hook(MASTER, cache, follow_up, "anthropic_messages")
    assert len(fake.select_bodies) == 1
    assert follow_up["model"] == "claude-opus-5-5" and follow_up["output_config"] == {"effort": "high"}
    assert follow_up["litellm_metadata"]["airouter_decision_id"] == "d-1"

    prompt = cc(model="claude-code-auto", call_id="c-3", prompt="p-2")
    await cb.async_pre_call_hook(MASTER, cache, prompt, "anthropic_messages")
    assert prompt["model"] == "claude-opus-5-5" and prompt["output_config"] == {"effort": "medium"}
    assert prompt["litellm_metadata"]["airouter_decision_id"] == "d-2"

    await cb.async_log_success_event(success("c-2", group="claude-opus-5-5",
                                             metadata=follow_up["litellm_metadata"]), None, None, None)
    await cb.flush()
    [report] = fake.report_bodies[0]["reports"]
    assert (report["decision_id"], report["model"], report["effort"]) == ("d-1", "claude-opus-5-5", "high")
    assert report["cache_read_input_tokens"] == 48_000


async def test_routed_session_never_rewrites_a_budget_thinking_request(monkeypatch):
    cb, _ = make(monkeypatch, shadow="")
    data = cc(model="claude-code-auto", thinking={"type": "enabled", "budget_tokens": 4000}, output_config=None)
    del data["output_config"]
    await cb.async_pre_call_hook(MASTER, FakeCache(), data, "anthropic_messages")
    assert data["model"] == "claude-opus-5-5" and "output_config" not in data


async def test_routed_session_falls_back_to_the_default_when_the_router_fails(monkeypatch):
    fake = FakeSessionRouter()
    fake.handler = lambda request: (httpx.Response(200, json=CATALOG) if request.url.path == "/v1/models"
                                    else httpx.Response(503))
    cb, _ = make(monkeypatch, shadow="", fake=fake)
    data = cc(model="claude-code-auto")
    await cb.async_pre_call_hook(MASTER, FakeCache(), data, "anthropic_messages")
    assert data["model"] == "claude-code-auto" and data["output_config"] == {"effort": "high"}


async def test_routed_session_keeps_its_model_when_the_router_fails_mid_session(monkeypatch):
    cb, fake = make(monkeypatch, shadow="")
    cache = FakeCache()
    first = cc(model="claude-code-auto")
    await cb.async_pre_call_hook(MASTER, cache, first, "anthropic_messages")
    assert first["model"] == "claude-opus-5-5"
    handler = fake.handler
    fake.handler = lambda request: httpx.Response(503) if request.url.path == "/v1/select" else handler(request)
    monkeypatch.setattr(cb, "_http", lambda: httpx.AsyncClient(base_url="https://airouter.test",
                                                                transport=httpx.MockTransport(fake.handler)))
    prompt = cc(model="claude-code-auto", call_id="c-2", prompt="p-2")
    await cb.async_pre_call_hook(MASTER, cache, prompt, "anthropic_messages")
    assert prompt["model"] == "claude-opus-5-5" and prompt["output_config"] == {"effort": "high"}


# -- usage reports


def test_cache_tokens_come_from_litellms_usage_object():
    assert ar.usage_cache_tokens({"metadata": {"usage_object": {"cache_read_input_tokens": 7,
                                                                "cache_creation_input_tokens": 3}}}) == {
        "cache_read_input_tokens": 7, "cache_creation_input_tokens": 3}
    assert ar.usage_cache_tokens({"metadata": {"usage_object": {"prompt_tokens_details": {
        "cached_tokens": 5, "cache_write_tokens": 2}}}}) == {"cache_read_input_tokens": 5,
                                                              "cache_creation_input_tokens": 2}
    assert ar.usage_cache_tokens({}) == {}
