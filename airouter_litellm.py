"""AI Router model selection for a LiteLLM proxy.

Clients send requests to a virtual model. Any model_list entry with an ``airouter``
block in its ``model_info`` is one, so a proxy can offer as many as it needs, each
with its own candidate models and weighting (for example one per use case or per
project). The entry named by ``AIROUTER_VIRTUAL_MODEL`` (default ``airouter-auto``)
is a virtual model as well, with all models as candidates and the AI Router
organization's weighting. Before LiteLLM routes a request to a virtual model, this
callback asks the AI Router Decision API which candidate fits the prompt and
rewrites the request to that model group. Keys, deployments, budgets and spend
tracking stay in LiteLLM.

Any failure (AI Router unreachable, timeout, no evidence, no allowed candidate)
leaves the request on the virtual model, which is a regular model_list entry that
points at its default model. The AI Router can therefore never block a request.

After each executed call the token usage is queued and reported to
``/v1/usage-reports`` in the background, so the AI Router dashboard shows actual
usage and savings.

Shadow mode (``AIROUTER_SHADOW_MODELS``) observes requests to regular model groups
without changing them: the AI Router ranks each observed request in the background
and records its decision as a shadow decision, the request runs on the model the
client asked for, and its usage is reported against that decision. The pilot report
then compares what ran with what the AI Router would have chosen.

Claude Code sessions (recognised by Claude Code's user agent or its gateway hint
headers) are handled per session instead of per request: a session keeps its model
for as long as its prompt cache lives, so the AI Router is asked only where a
decision can change something (session start, new prompt, new agent, after a
compaction, expired cache), and tool follow-ups reuse the session's model and effort
from a small per-session memory in LiteLLM's cache. Auxiliary requests (session
titles, prompt suggestions, classifiers) are never touched.

Install: put this file next to the proxy's config.yaml (or ``pip install``) and add
``airouter_litellm.selection`` to ``litellm_settings.callbacks``. Configuration is
read from environment variables, see README.md.
"""

# No "from __future__ import annotations": LiteLLM loads a callback file next to the
# config without registering it in sys.modules, and dataclasses then fail to resolve
# string annotations at import time.

import asyncio
import json
import logging
import math
import os
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import httpx

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # pragma: no cover - allows unit tests without litellm
    class CustomLogger:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass


__version__ = "0.4.1"

logger = logging.getLogger("airouter_litellm")
if os.environ.get("AIROUTER_LOG_LEVEL"):
    logger.setLevel(os.environ["AIROUTER_LOG_LEVEL"].upper())
    if not logger.handlers:
        _handler = logging.StreamHandler()
        _handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logger.addHandler(_handler)

METADATA_DECISION_ID = "airouter_decision_id"
METADATA_MODEL = "airouter_model"
METADATA_VIRTUAL_MODEL = "airouter_virtual_model"
METADATA_EFFORT = "airouter_effort"

CONFIG_KEY = "airouter"  # model_info block that makes a model_list entry a virtual model
WEIGHTING_KEYS = frozenset({"quality", "costs", "latency"})

# Call types this callback acts on. Everything else passes through untouched.
CHAT_CALL_TYPES = frozenset({"completion", "acompletion"})
ANTHROPIC_CALL_TYPES = frozenset({"anthropic_messages", "aanthropic_messages"})
RESPONSES_CALL_TYPES = frozenset({"responses", "aresponses"})
SUPPORTED_CALL_TYPES = CHAT_CALL_TYPES | ANTHROPIC_CALL_TYPES | RESPONSES_CALL_TYPES

# Claude Code: the user agent it sends on every request (``claude-cli/2.1.283 (external, sdk-cli)``, measured
# 2026-11-21) and the gateway hint headers it adds with CLAUDE_CODE_GATEWAY_HINT_HEADERS=1.
CLAUDE_CODE_USER_AGENT = re.compile(r"^claude-cli/")
CLAUDE_CODE_HINT_PREFIX = "x-claude-code-"
CLAUDE_CODE_HARNESS = "claude-code"
REQUEST_CLASSES = frozenset({"main", "subagent", "workflow", "compaction", "auxiliary"})
COMPACTION_TRIGGERS = frozenset({"auto", "manual", "reactive"})
AGENT_CLASSES = frozenset({"subagent", "workflow"})
# share of AIROUTER_SELECT_TIMEOUT_MS a session request waits for the AI Router's answer; the rest is for the memory
SESSION_ASK_SHARE = 0.8
# Anthropic's prompt cache lives 5 minutes unless a request asks for the 1 hour TTL (cache_control.ttl "1h").
DEFAULT_CACHE_TTL_S = 300.0
LONG_CACHE_TTL_S = 3600.0
# How long the per-session memory is kept after a session's last request. A session idle that long has lost its
# prompt cache anyway, so a forgotten session simply starts over with a model decision.
SESSION_MEMORY_TTL_S = 86_400


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str = "https://api.airouter.io"
    virtual_model: str = "airouter-auto"
    select_timeout_s: float = 2.0
    model_map: dict[str, str] = field(default_factory=dict)
    exclude_models: frozenset[str] = frozenset()
    catalog_ttl_s: float = 600.0
    mapping_ttl_s: float = 60.0
    report_flush_interval_s: float = 5.0
    report_batch_size: int = 500
    report_queue_limit: int = 50_000
    # model groups observed in shadow mode; "*" observes every group that maps to the catalog
    shadow_models: frozenset[str] = frozenset()
    shadow_select_timeout_s: float = 30.0  # covers a cold start of the AI Router's prediction service
    shadow_max_concurrent: int = 16
    shadow_pending_limit: int = 10_000
    shadow_pending_ttl_s: float = 900.0
    shadow_failure_grace_s: float = 120.0  # a failed attempt can still be followed by a successful fallback

    @property
    def shadow_all(self) -> bool:
        return "*" in self.shadow_models

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        api_key = env.get("AIROUTER_API_KEY", "")
        model_map: dict[str, str] = {}
        raw_map = env.get("AIROUTER_MODEL_MAP", "").strip()
        if raw_map:
            loaded = json.loads(raw_map)
            if not isinstance(loaded, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in loaded.items()
            ):
                raise ValueError("AIROUTER_MODEL_MAP must be a JSON object of strings")
            model_map = loaded
        exclude = frozenset(
            name.strip() for name in env.get("AIROUTER_EXCLUDE_MODELS", "").split(",") if name.strip()
        )
        shadow = frozenset(
            name.strip() for name in env.get("AIROUTER_SHADOW_MODELS", "").split(",") if name.strip()
        )
        return cls(
            api_key=api_key,
            base_url=env.get("AIROUTER_BASE_URL", cls.base_url).rstrip("/"),
            virtual_model=env.get("AIROUTER_VIRTUAL_MODEL", cls.virtual_model),
            select_timeout_s=float(env.get("AIROUTER_SELECT_TIMEOUT_MS", "2000")) / 1000,
            model_map=model_map,
            exclude_models=exclude,
            shadow_models=shadow,
        )


# ----------------------------------------------------------------- prompt extraction


def _text_of(content: Any) -> str:
    """Flatten any provider's message content (string or content-part list) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif part.get("type") == "tool_result":
                parts.append(_text_of(part.get("content")))
    return "\n".join(p for p in parts if p)


def selection_messages(data: dict[str, Any]) -> list[dict[str, str]]:
    """Build plain {role, content} messages from chat, Anthropic or Responses payloads."""
    out: list[dict[str, str]] = []

    def add(role: Any, content: Any) -> None:
        text = _text_of(content)
        if text:
            out.append({"role": role if isinstance(role, str) else "user", "content": text})

    add("system", data.get("system"))  # Anthropic /v1/messages
    add("system", data.get("instructions"))  # Responses API

    messages = data.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                add(message.get("role"), message.get("content"))

    items = data.get("input")  # Responses API
    if isinstance(items, str):
        add("user", items)
    elif isinstance(items, list):
        for item in items:
            if isinstance(item, str):
                add("user", item)
            elif isinstance(item, dict):
                if item.get("type") in (None, "message"):
                    add(item.get("role"), item.get("content"))
                elif item.get("type") == "function_call_output":
                    add("tool", item.get("output"))
    return out


def request_effort(data: dict[str, Any], call_type: str) -> str | None:
    """The reasoning effort a request sends to its provider, None when it sends none.

    Chat completions carry ``reasoning_effort``, the Responses API ``reasoning.effort``,
    Anthropic ``/v1/messages`` ``output_config.effort`` (or LiteLLM's ``reasoning_effort``
    alias). Budget-style thinking (``thinking: {"type": "enabled", "budget_tokens": n}``)
    names no effort level and counts as none.
    """
    effort: Any = None
    if call_type in RESPONSES_CALL_TYPES:
        reasoning = data.get("reasoning")
        if isinstance(reasoning, dict):
            effort = reasoning.get("effort")
    elif call_type in ANTHROPIC_CALL_TYPES:
        output_config = data.get("output_config")
        if isinstance(output_config, dict):
            effort = output_config.get("effort")
        if effort is None:
            effort = data.get("reasoning_effort")
    else:
        effort = data.get("reasoning_effort")
    return effort if isinstance(effort, str) and effort else None


def _max_tokens(data: dict[str, Any]) -> int | None:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        value = data.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def request_headers(data: dict[str, Any]) -> dict[str, str]:
    """The client's HTTP headers as LiteLLM's proxy hands them to the hook, names in lower case."""
    request = data.get("proxy_server_request")
    headers = request.get("headers") if isinstance(request, dict) else None
    if not isinstance(headers, dict):
        return {}
    return {str(name).lower(): str(value) for name, value in headers.items()}


@dataclass(frozen=True)
class SessionRequest:
    """What a Claude Code request says about where it stands in its session (gateway hint headers)."""

    harness: str
    session_id: str | None = None
    request_class: str = "main"
    agent_id: str | None = None
    parent_agent_id: str | None = None
    agent_type: str | None = None
    prompt_id: str | None = None
    compaction: str | None = None
    context_compacted: str | None = None

    @property
    def is_agent(self) -> bool:
        """A subagent, workflow agent or fork: it has a memory of its own, keyed by its agent id."""
        return bool(self.agent_id) and (self.request_class in AGENT_CLASSES or self.agent_type == "fork")

    @property
    def is_compaction(self) -> bool:
        return self.request_class == "compaction" or self.compaction is not None


def claude_code_request(data: dict[str, Any]) -> SessionRequest | None:
    """The session view of a Claude Code request, None for any other client.

    Claude Code is recognised by its user agent or by any of its hint headers, never by the
    request format: an Anthropic-format request of another client is a request like any other.
    """
    headers = request_headers(data)
    hints = {name[len(CLAUDE_CODE_HINT_PREFIX):]: value for name, value in headers.items()
             if name.startswith(CLAUDE_CODE_HINT_PREFIX) and value}
    if not hints and not CLAUDE_CODE_USER_AGENT.match(headers.get("user-agent", "")):
        return None
    request_class = hints.get("request-class", "main")
    compaction = hints.get("compaction")
    compacted = hints.get("context-compacted")
    return SessionRequest(
        harness=CLAUDE_CODE_HARNESS,
        session_id=hints.get("session-id"),
        request_class=request_class if request_class in REQUEST_CLASSES else "main",
        agent_id=hints.get("agent-id"),
        parent_agent_id=hints.get("parent-agent-id"),
        agent_type=hints.get("agent-type"),
        prompt_id=hints.get("prompt-id"),
        compaction=compaction if compaction in COMPACTION_TRIGGERS else None,
        context_compacted=compacted if compacted in COMPACTION_TRIGGERS else None,
    )


def cache_ttl_seconds(data: dict[str, Any]) -> float:
    """The prompt cache lifetime a request asks for: 1 hour when any cache breakpoint says ``ttl: "1h"``."""

    def long_ttl(value: Any) -> bool:
        if isinstance(value, dict):
            control = value.get("cache_control")
            if isinstance(control, dict) and control.get("ttl") == "1h":
                return True
            return any(long_ttl(v) for k, v in value.items() if k in ("content", "system", "messages", "tools"))
        if isinstance(value, list):
            return any(long_ttl(v) for v in value)
        return False

    return LONG_CACHE_TTL_S if long_ttl({k: data.get(k) for k in ("system", "messages", "tools")}) else DEFAULT_CACHE_TTL_S


def usage_cache_tokens(payload: dict[str, Any]) -> dict[str, int]:
    """Cache read and write tokens of a call (both part of its input tokens), from LiteLLM's usage object."""
    metadata = payload.get("metadata")
    usage = metadata.get("usage_object") if isinstance(metadata, dict) else None
    if not isinstance(usage, dict):
        return {}
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    read = usage.get("cache_read_input_tokens")
    if not isinstance(read, int):
        read = details.get("cached_tokens")
    written = usage.get("cache_creation_input_tokens")
    if not isinstance(written, int):
        written = details.get("cache_write_tokens")
    if not isinstance(written, int):
        written = details.get("cache_creation_tokens")
    out: dict[str, int] = {}
    if isinstance(read, int) and read >= 0:
        out["cache_read_input_tokens"] = read
    if isinstance(written, int) and written >= 0:
        out["cache_creation_input_tokens"] = written
    return out


# -------------------------------------------------------------------- model mapping

_DATE_SUFFIX = re.compile(r"(@\d{8}|-\d{8}|-\d{4}-\d{2}-\d{2}|-v\d+(:\d+)?)$")
_VENDOR_PREFIX = re.compile(r"^(?:[a-z]{2,4}\.)?(?:anthropic|meta|mistral|amazon|cohere|ai21|deepseek|qwen|openai|google)\.")


def model_identities(litellm_params: dict[str, Any], model_info: dict[str, Any]) -> list[str]:
    """Names under which a deployment's underlying model may appear in the AI Router catalog.

    ``model_info.base_model`` wins (LiteLLM uses it for cost tracking of e.g. Azure
    deployments with custom names), then ``litellm_params.model``. Provider prefixes
    (``azure/``, ``vertex_ai/``, ``bedrock/anthropic.``) and version suffixes are stripped.
    """
    raw: list[str] = []
    for value in (model_info.get("base_model"), litellm_params.get("model")):
        if isinstance(value, str) and value:
            raw.append(value)
    identities: list[str] = []
    for value in raw:
        last = value.split("/")[-1]
        candidates = [value, last, _VENDOR_PREFIX.sub("", last)]  # bedrock "anthropic.claude-..."
        for candidate in list(candidates):
            stripped = candidate
            while True:
                shorter = _DATE_SUFFIX.sub("", stripped)
                if shorter == stripped:
                    break
                stripped = shorter
            candidates.append(stripped)
        for candidate in candidates:
            if candidate and candidate not in identities:
                identities.append(candidate)
    return identities


@dataclass(frozen=True)
class Mapping:
    to_local: dict[str, str]  # AI Router catalog name -> proxy model_name
    to_catalog: dict[str, str]  # proxy model_name -> AI Router catalog name
    unmapped: tuple[str, ...]  # proxy model_names without a catalog match


def build_mapping(
    deployments: list[dict[str, Any]],
    catalog: dict[str, str],
    settings: Settings,
) -> Mapping:
    """Match the proxy's model groups to AI Router catalog names.

    ``catalog`` maps every known name (catalog id and, when the AI Router exposes them,
    aliases) in lower case to its catalog id. Explicit ``AIROUTER_MODEL_MAP`` entries
    (catalog name -> proxy model_name) take precedence over automatic matches. When two
    model groups resolve to the same catalog model, the first one in the model list wins.
    Virtual models are never candidates themselves.
    """
    virtual = find_virtual_models(deployments, settings)
    to_local: dict[str, str] = {}
    seen_groups: list[str] = []
    automatic: dict[str, str] = {}
    for deployment in deployments:
        group = deployment.get("model_name")
        if not isinstance(group, str) or group in virtual:
            continue
        if group in settings.exclude_models:
            continue
        if group not in seen_groups:
            seen_groups.append(group)
        if group in automatic.values():
            continue
        names = [group] + model_identities(
            deployment.get("litellm_params") or {}, deployment.get("model_info") or {}
        )
        for name in names:
            catalog_id = catalog.get(name.lower())
            if catalog_id and catalog_id not in automatic:
                automatic[catalog_id] = group
                break
    to_local.update(automatic)
    for catalog_name, group in settings.model_map.items():
        catalog_id = catalog.get(catalog_name.lower(), catalog_name)
        to_local = {k: v for k, v in to_local.items() if v != group}
        to_local[catalog_id] = group
    to_catalog = {group: catalog_id for catalog_id, group in to_local.items()}
    unmapped = tuple(g for g in seen_groups if g not in to_catalog)
    return Mapping(to_local=to_local, to_catalog=to_catalog, unmapped=unmapped)


# ------------------------------------------------------------------- virtual models


@dataclass(frozen=True)
class VirtualModel:
    """A model group whose requests the AI Router routes.

    ``candidates`` are proxy model_names (None: every mapped model group), ``weighting``
    the boost factors sent to the Decision API (None: the AI Router organization's
    preferences). ``error`` is set when the ``airouter`` block is invalid; such a virtual
    model is never routed and its requests stay on its default model.
    """

    name: str
    candidates: tuple[str, ...] | None = None
    weighting: dict[str, float] | None = None
    default_identities: tuple[str, ...] = ()
    error: str | None = None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def parse_virtual_model(name: str, raw: Any, deployment: dict[str, Any]) -> VirtualModel:
    """Validate one ``model_info.airouter`` block.

    Accepted forms: absent or ``true`` (all models, organization weighting) or a mapping
    with the optional keys ``models`` (list of proxy model_names) and ``weighting``
    (``quality``, ``costs`` and ``latency``, each a non-negative number, all three required
    as in the Decision API).
    """
    identities = tuple(model_identities(deployment.get("litellm_params") or {}, deployment.get("model_info") or {}))

    def invalid(reason: str) -> VirtualModel:
        return VirtualModel(name=name, default_identities=identities, error=reason)

    if raw is None or raw is True:
        return VirtualModel(name=name, default_identities=identities)
    if not isinstance(raw, dict):
        return invalid("model_info.airouter must be true or a mapping with 'models' and/or 'weighting'")
    unknown = sorted(set(raw) - {"models", "weighting"})
    if unknown:
        return invalid(f"unknown key(s) in model_info.airouter: {', '.join(unknown)}")

    candidates: tuple[str, ...] | None = None
    if raw.get("models") is not None:
        models = raw["models"]
        if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
            return invalid("model_info.airouter.models must be a non-empty list of model names")
        candidates = tuple(dict.fromkeys(models))

    weighting: dict[str, float] | None = None
    if raw.get("weighting") is not None:
        w = raw["weighting"]
        if not isinstance(w, dict) or set(w) != WEIGHTING_KEYS or not all(_number(v) for v in w.values()):
            return invalid(
                "model_info.airouter.weighting needs quality, costs and latency, each a non-negative number"
            )
        weighting = {key: float(w[key]) for key in ("quality", "costs", "latency")}

    return VirtualModel(name=name, candidates=candidates, weighting=weighting, default_identities=identities)


def find_virtual_models(deployments: list[dict[str, Any]], settings: Settings) -> dict[str, VirtualModel]:
    """Virtual models of the proxy: entries with an ``airouter`` block plus AIROUTER_VIRTUAL_MODEL.

    The first deployment of a model group defines its configuration; give every deployment
    of a virtual model group the same block.
    """
    found: dict[str, VirtualModel] = {}
    for deployment in deployments:
        name = deployment.get("model_name")
        if not isinstance(name, str) or name in found:
            continue
        info = deployment.get("model_info") or {}
        raw = info.get(CONFIG_KEY) if hasattr(info, "get") else None
        if raw is None and name != settings.virtual_model:
            continue
        if raw is False:  # explicit opt-out, also for the AIROUTER_VIRTUAL_MODEL name
            continue
        found[name] = parse_virtual_model(name, raw, deployment)
    return found


# ------------------------------------------------------------------- session memory

# entries of the process-local stand-in when LiteLLM hands the hook no cache
LOCAL_SESSION_LIMIT = 10_000


class SessionMemory:
    """The per-session and per-agent memory of coding-agent sessions.

    Lives in the ``cache`` LiteLLM hands to the pre-call hook (a DualCache: in memory, plus
    Redis when the proxy has one, so several proxy instances share it); without one, a
    process-local dict stands in. An entry holds the model and effort the session (or agent)
    runs on, its last prompt id, the wall-clock time of its last request, its last decision id,
    whether its last request was a compaction, and the model the client asked for first.
    """

    def __init__(self, cache: Any, local: dict[str, tuple[float, dict[str, Any]]]):
        usable = hasattr(cache, "async_get_cache") and hasattr(cache, "async_set_cache")
        self._cache = cache if usable else None
        self._local = local

    @staticmethod
    def key(session_id: str, agent_id: str | None = None) -> str:
        return f"airouter:session:{session_id}" + (f":agent:{agent_id}" if agent_id else "")

    async def get(self, key: str) -> dict[str, Any]:
        if self._cache is not None:
            value = await self._cache.async_get_cache(key)
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = None
            return dict(value) if isinstance(value, dict) else {}
        entry = self._local.get(key)
        if entry is None or time.monotonic() - entry[0] > SESSION_MEMORY_TTL_S:
            return {}
        return dict(entry[1])

    async def set(self, key: str, value: dict[str, Any]) -> None:
        if self._cache is not None:
            await self._cache.async_set_cache(key, dict(value), ttl=SESSION_MEMORY_TTL_S)
            return
        if key not in self._local and len(self._local) >= LOCAL_SESSION_LIMIT:
            del self._local[min(self._local, key=lambda k: self._local[k][0])]
        self._local[key] = (time.monotonic(), dict(value))


@dataclass(frozen=True)
class SessionStep:
    """How a session request is handled: ``ask`` the AI Router, or answer locally with ``action`` and ``reason``
    (the AI Router's own rule for that request, see its docs/select-api.md)."""

    ask: bool
    action: str = "keep"
    reason: str = ""


def session_step(request: SessionRequest, current: dict[str, Any] | None, new_prompt: bool,
                 context_compacted: str | None, expired: bool) -> SessionStep:
    """Whether a decision of the AI Router can change something for this request.

    Mirrors the AI Router's session rules: the model is chosen at the start of a session or
    agent, after a compaction and after the cache expired, the effort on a new prompt; every
    other request keeps what the session (or agent) runs on, without a call. Auxiliary
    requests are left untouched.
    """
    if request.request_class == "auxiliary":
        return SessionStep(ask=False, action="untouched", reason="auxiliary")
    if request.is_compaction:
        return SessionStep(ask=current is None, reason="compaction")
    if request.agent_type == "fork":
        return SessionStep(ask=current is None, reason="fork")
    if request.request_class in AGENT_CLASSES:
        return SessionStep(ask=current is None, reason="agent_continues")
    if current is None or context_compacted or expired or new_prompt:
        return SessionStep(ask=True)
    return SessionStep(ask=False, reason="same_prompt")


# ------------------------------------------------------------------------ callback


@dataclass
class Observation:
    """A request observed in shadow mode, waiting for its decision and its outcome."""

    task: "asyncio.Task[str | None]"
    effort: str | None
    created_at: float
    failed_at: float | None = None


class AiRouterSelection(CustomLogger):
    def __init__(self, settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__()
        self._settings = settings
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._catalog: dict[str, str] = {}
        self._catalog_at = 0.0
        self._catalog_task: asyncio.Task[None] | None = None
        self._mapping: Mapping | None = None
        self._mapping_at = 0.0
        self._warned_unmapped: set[str] = set()
        self._virtual: dict[str, VirtualModel] = {}
        self._virtual_at: float | None = None
        self._warned: set[str] = set()
        self._reports: deque[dict[str, Any]] = deque()
        self._flusher: asyncio.Task[None] | None = None
        self._observations: dict[str, Observation] = {}
        self._shadow_in_flight = 0
        self._shadow_skip_logged_at: float | None = None
        self._local_sessions: dict[str, tuple[float, dict[str, Any]]] = {}
        self._session_tasks: dict[str, "asyncio.Task[str | None]"] = {}

    # -- infrastructure

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = Settings.from_env()
        return self._settings

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.settings.base_url,
                headers={"Authorization": f"Bearer {self.settings.api_key}"},
                transport=self._transport,
            )
        return self._client

    @staticmethod
    def _proxy_router() -> Any:
        from litellm.proxy import proxy_server

        return proxy_server.llm_router

    async def _fetch_catalog(self) -> None:
        try:
            response = await self._http().get("/v1/models", timeout=10.0)
            response.raise_for_status()
            catalog: dict[str, str] = {}
            for entry in response.json().get("data", []):
                model_id = entry.get("id")
                if not isinstance(model_id, str):
                    continue
                catalog.setdefault(model_id.lower(), model_id)
                for alias in entry.get("aliases") or []:
                    if isinstance(alias, str):
                        catalog.setdefault(alias.lower(), model_id)
            self._catalog, self._catalog_at = catalog, time.monotonic()
            self._mapping = None  # rebuild against the new catalog
        except Exception as exc:  # keep the last known catalog, retry in 30 s
            logger.warning("airouter: catalog refresh failed, keeping previous catalog: %r", exc)
            self._catalog_at = time.monotonic() - self.settings.catalog_ttl_s + 30.0

    async def _load_catalog(self) -> dict[str, str]:
        """Return the catalog without making a request wait for a refresh.

        A stale catalog is refreshed in the background while requests keep using it. Only
        the very first request after start waits for the catalog, inside the selection budget.
        """
        stale = time.monotonic() - self._catalog_at >= self.settings.catalog_ttl_s
        if (not self._catalog or stale) and (self._catalog_task is None or self._catalog_task.done()):
            self._catalog_task = asyncio.get_running_loop().create_task(self._fetch_catalog())
        if not self._catalog and self._catalog_task is not None:
            await asyncio.shield(self._catalog_task)  # a budget timeout must not cancel the fetch
        return self._catalog

    async def mapping(self, llm_router: Any) -> Mapping:
        catalog = await self._load_catalog()  # cheap; starts a background refresh when stale
        now = time.monotonic()
        if self._mapping is not None and now - self._mapping_at < self.settings.mapping_ttl_s:
            return self._mapping
        deployments = list(getattr(llm_router, "model_list", None) or [])
        mapping = build_mapping(deployments, catalog, self.settings)
        for group in mapping.unmapped:
            if group not in self._warned_unmapped:
                self._warned_unmapped.add(group)
                logger.warning(
                    "airouter: model group %r has no AI Router catalog match and is never selected; "
                    "map it with AIROUTER_MODEL_MAP or ask AI Router support to add the model",
                    group,
                )
        if catalog:
            self._mapping, self._mapping_at = mapping, now
        return mapping

    def _warn_once(self, message: str, *args: Any, level: int = logging.WARNING) -> None:
        key = message % args
        if key not in self._warned:
            self._warned.add(key)
            logger.log(level, message, *args)

    def virtual_models(self, llm_router: Any) -> dict[str, VirtualModel]:
        """Virtual models of the proxy, re-read with the mapping TTL (models added via UI or API)."""
        now = time.monotonic()
        if self._virtual_at is not None and now - self._virtual_at < self.settings.mapping_ttl_s:
            return self._virtual
        deployments = list(getattr(llm_router, "model_list", None) or [])
        self._virtual, self._virtual_at = find_virtual_models(deployments, self.settings), now
        for virtual in self._virtual.values():
            if virtual.error:
                self._warn_once(
                    "airouter: virtual model %r is not routed, its requests stay on its default model: %s",
                    virtual.name, virtual.error, level=logging.ERROR,
                )
        return self._virtual

    def _candidate_groups(self, virtual: VirtualModel, mapping: Mapping) -> list[str]:
        if virtual.candidates is None:
            return list(mapping.to_catalog)
        groups: list[str] = []
        for group in virtual.candidates:
            if group in mapping.to_catalog:
                groups.append(group)
            elif group in self._virtual:
                self._warn_once("airouter: virtual model %r lists virtual model %r as a candidate, ignored",
                                virtual.name, group)
            else:
                self._warn_once(
                    "airouter: virtual model %r lists %r, which is no model group of this proxy with an AI Router "
                    "catalog match (or is excluded), ignored", virtual.name, group,
                )
        return groups

    async def _allowed_groups(self, groups: list[str], user_api_key_dict: Any, llm_router: Any) -> list[str]:
        """Keep only model groups the calling key (and its team) may use.

        LiteLLM checks model access before pre-call hooks run, for the virtual model
        only, so the rewritten target has to be authorized here with LiteLLM's own check.
        """
        from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

        allowed: list[str] = []
        for group in groups:
            try:
                await can_key_call_resolved_model(
                    model=group,
                    llm_model_list=llm_router.model_list,
                    valid_token=user_api_key_dict,
                    llm_router=llm_router,
                )
                allowed.append(group)
            except Exception:
                continue
        return allowed

    # -- request path

    async def async_pre_call_hook(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: Any) -> dict:
        call_type = str(getattr(call_type, "value", call_type))
        try:
            session_request = claude_code_request(data)
        except Exception as exc:
            logger.warning("airouter: request not classified: %r", exc)
            session_request = None
        if session_request is not None:
            # One budget as below; in shadow mode only the session memory is awaited, never the AI Router.
            try:
                return await asyncio.wait_for(
                    self._session(user_api_key_dict, cache, data, call_type, session_request),
                    timeout=self.settings.select_timeout_s,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "airouter: session request skipped: no decision within %.0f ms",
                    self.settings.select_timeout_s * 1000,
                )
            except Exception as exc:
                logger.warning("airouter: session request skipped: %r", exc)
            return data
        try:
            self._observe(data, call_type)  # never awaits: an observed request does not wait for the AI Router
        except Exception as exc:
            logger.warning("airouter: shadow observation skipped: %r", exc)
        # One budget for the whole selection step (catalog, access checks, decision), so
        # AIROUTER_SELECT_TIMEOUT_MS is the most a request can ever wait for the AI Router.
        # _select mutates data only after its last await, so a timeout leaves it untouched.
        try:
            return await asyncio.wait_for(
                self._select(user_api_key_dict, data, call_type),
                timeout=self.settings.select_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "airouter: selection skipped: no decision within %.0f ms", self.settings.select_timeout_s * 1000
            )
            return data
        except Exception as exc:  # never break a request because of the AI Router
            logger.warning("airouter: selection skipped: %r", exc)
            return data

    async def _select(self, user_api_key_dict: Any, data: dict, call_type: str) -> dict:
        settings = self.settings
        requested = data.get("model")
        if not isinstance(requested, str) or call_type not in SUPPORTED_CALL_TYPES:
            return data
        llm_router = self._proxy_router()
        virtual = self.virtual_models(llm_router).get(requested)
        if virtual is None or virtual.error:
            return data
        if not settings.api_key:
            logger.warning("airouter: AIROUTER_API_KEY is not set, staying on %s", requested)
            return data
        messages = selection_messages(data)
        if not messages:
            return data
        mapping = await self.mapping(llm_router)
        groups = await self._allowed_groups(self._candidate_groups(virtual, mapping), user_api_key_dict, llm_router)
        if not groups:
            return data
        body: dict[str, Any] = {
            "messages": messages,
            "models": [mapping.to_catalog[g] for g in groups],
            "tools": bool(data.get("tools")),
        }
        if virtual.weighting is not None:
            body["weighting"] = dict(virtual.weighting)
        default_catalog = self._default_catalog_model(virtual)
        if default_catalog in body["models"]:
            body["model"] = default_catalog
        max_tokens = _max_tokens(data)
        if max_tokens:
            body["max_tokens"] = max_tokens

        started = time.monotonic()
        response = await self._http().post("/v1/select", json=body, timeout=None)  # bounded by wait_for
        response.raise_for_status()
        decision = response.json()
        candidates = decision.get("candidates") or []
        if not candidates:
            return data  # no evidence for this prompt: default model
        best = candidates[0]
        target = mapping.to_local.get(best.get("model"))
        if target is None or target not in groups:
            return data
        data["model"] = target
        self._apply_effort(data, call_type, best.get("effort"))
        effort = request_effort(data, call_type)
        # On Anthropic and Responses routes "metadata" is a provider parameter that would be
        # forwarded upstream; LiteLLM's own request metadata lives in "litellm_metadata" there.
        metadata_key = "metadata" if call_type in CHAT_CALL_TYPES else "litellm_metadata"
        metadata = data.setdefault(metadata_key, {})
        if isinstance(metadata, dict):
            # The rewrite replaces the requested model, so keep the virtual model visible in
            # LiteLLM's spend logs and callbacks.
            metadata[METADATA_VIRTUAL_MODEL] = virtual.name
            if decision.get("decision_id"):
                metadata[METADATA_DECISION_ID] = decision["decision_id"]
                metadata[METADATA_MODEL] = best["model"]
                metadata[METADATA_EFFORT] = effort
        logger.info(
            "airouter: %s -> %s (%s) in %.0f ms",
            virtual.name, target, best.get("model"), (time.monotonic() - started) * 1000,
        )
        return data

    # -- coding-agent sessions

    async def _session(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: str,
                       request: SessionRequest) -> dict:
        """A request of a coding-agent session: routed on a virtual model, observed in shadow mode.

        The memory says where the session stands; the AI Router is asked only when its decision
        can change something (``session_step``). Routing applies the session's model and effort
        to every request of the session, so tool follow-ups stay on the cached model.
        """
        settings = self.settings
        group = data.get("model")
        if not isinstance(group, str) or call_type not in SUPPORTED_CALL_TYPES or not settings.api_key:
            return data
        llm_router = self._proxy_router()
        virtual = self.virtual_models(llm_router).get(group)
        routed = virtual is not None and virtual.error is None
        if not routed and not self._is_observed(group, llm_router):
            return data
        if not request.session_id:
            self._warn_once(
                "airouter: Claude Code requests without x-claude-code-session-id are left unchanged and not observed; "
                "set CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 in Claude Code's environment",
            )
            return data
        mapping = await self.mapping(llm_router)
        if routed:
            groups = await self._allowed_groups(self._candidate_groups(virtual, mapping), user_api_key_dict,
                                                llm_router)
            if not groups:
                return data
            requested_model = self._default_catalog_model(virtual)
        else:
            groups = []
            requested_model = mapping.to_catalog.get(group)
            if requested_model is None:
                self._warn_once("airouter: model group %r has no AI Router catalog match and is not observed", group)
                return data

        memory = SessionMemory(cache, self._local_sessions)
        main_key = SessionMemory.key(request.session_id)
        main = await memory.get(main_key)
        state_key = SessionMemory.key(request.session_id, request.agent_id) if request.is_agent else main_key
        state = main if state_key == main_key else await memory.get(state_key)
        # forks and compaction requests read the session's cache: they run on the session's model
        session_level = request.is_compaction or request.agent_type == "fork"
        current = self._current(main if session_level else state)

        now = time.time()
        ttl = cache_ttl_seconds(data)
        age = now - state["last_at"] if isinstance(state.get("last_at"), (int, float)) else None
        is_main = not request.is_agent and not request.is_compaction and request.request_class == "main"
        new_prompt = bool(request.prompt_id) and request.prompt_id != state.get("prompt_id")
        # Claude Code does not always send x-claude-code-context-compacted (not after a headless --resume,
        # measured 2026-11-21): the first main request after a compaction request counts as compacted too.
        compacted = request.context_compacted or (main.get("compacted") if is_main else None)
        expired = age is not None and age > ttl
        step = session_step(request, current, new_prompt, compacted, expired)

        effort = request_effort(data, call_type)
        if step.action == "untouched":
            self._log_session(request, step.action, step.reason, None, shadow=not routed, asked=False)
            return data

        context: dict[str, Any] = {"harness": request.harness, "id": request.session_id,
                                   "request_class": request.request_class, "new_prompt": new_prompt,
                                   "cache_ttl_seconds": ttl}
        for name in ("agent_id", "parent_agent_id", "agent_type", "prompt_id", "compaction"):
            if getattr(request, name):
                context[name] = getattr(request, name)
        if compacted and is_main:
            context["context_compacted"] = compacted
        if age is not None:
            context["cache_age_seconds"] = round(max(age, 0.0), 3)
        if current is not None:
            context["current"] = current

        # what the memory keeps whatever the decision
        state.update(last_at=now)
        state.setdefault("requested_model", requested_model)
        if request.prompt_id and not request.is_compaction:
            state["prompt_id"] = request.prompt_id
        if request.is_compaction:
            state["compacted"] = request.compaction or "auto"
        elif is_main:
            state.pop("compacted", None)
        if session_level and current is not None and state_key != main_key:
            state.update(model=current["model"], effort=current.get("effort"))

        if routed:
            return await self._route_session(data, call_type, request, step, context, state, state_key, memory,
                                             virtual, mapping, groups, requested_model)
        await self._observe_session(data, call_type, request, step, context, state, state_key, memory,
                                    requested_model, effort)
        return data

    @staticmethod
    def _current(state: dict[str, Any]) -> dict[str, Any] | None:
        model = state.get("model")
        if not isinstance(model, str) or not model:
            return None
        return {"model": model, "effort": state.get("effort")}

    def _session_body(self, data: dict, context: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": selection_messages(data), "tools": bool(data.get("tools")),
                                "session": context}
        max_tokens = _max_tokens(data)
        if max_tokens:
            body["max_tokens"] = max_tokens
        return body

    async def _route_session(self, data: dict, call_type: str, request: SessionRequest, step: SessionStep,
                             context: dict[str, Any], state: dict[str, Any], state_key: str, memory: SessionMemory,
                             virtual: VirtualModel, mapping: Mapping, groups: list[str],
                             requested_model: str | None) -> dict:
        current = context.get("current")
        action, reason = step.action, step.reason
        if step.ask:
            body = self._session_body(data, context)
            if not body["messages"]:
                return data
            body["models"] = [mapping.to_catalog[g] for g in groups]
            if virtual.weighting is not None:
                body["weighting"] = dict(virtual.weighting)
            if requested_model in body["models"]:
                body["model"] = requested_model
            try:
                # inside the hook's budget, so that a late answer still leaves time to keep the session's model
                response = await asyncio.wait_for(self._http().post("/v1/select", json=body, timeout=None),
                                                  timeout=self.settings.select_timeout_s * SESSION_ASK_SHARE)
                response.raise_for_status()
                decision = response.json()
            except Exception as exc:
                if current is None:
                    raise
                # A session that already runs on a model stays on it: falling back to the virtual model's default
                # would change the model mid-session and throw its prompt cache away.
                logger.warning("airouter: no session decision (%r), keeping %s/%s", exc, current["model"],
                               current.get("effort"))
                decision = {"session": {"action": "keep", "reason": "router_unavailable"}}
            answer = decision.get("session") if isinstance(decision.get("session"), dict) else {}
            action, reason = answer.get("action", "keep"), answer.get("reason", "")
            if isinstance(answer.get("model"), str) and answer["model"]:
                current = {"model": answer["model"], "effort": answer.get("effort")}
            if isinstance(decision.get("decision_id"), str) and decision["decision_id"]:
                state["decision_id"] = decision["decision_id"]
        target = mapping.to_local.get(current["model"]) if current else None
        if target is None or target not in groups:
            # nothing applicable: the request stays on the virtual model's default, the memory learns nothing
            await memory.set(state_key, state)
            self._log_session(request, action, reason or "not_applicable", None, shadow=False, asked=step.ask)
            return data
        state.update(model=current["model"], effort=current.get("effort"))
        data["model"] = target
        self._set_effort(data, call_type, current.get("effort"))
        metadata_key = "metadata" if call_type in CHAT_CALL_TYPES else "litellm_metadata"
        metadata = data.setdefault(metadata_key, {})
        if isinstance(metadata, dict):
            metadata[METADATA_VIRTUAL_MODEL] = virtual.name
            if state.get("decision_id"):
                # tool follow-ups and other kept requests report under the session's last decision
                metadata[METADATA_DECISION_ID] = state["decision_id"]
                metadata[METADATA_MODEL] = current["model"]
                metadata[METADATA_EFFORT] = request_effort(data, call_type)
        await memory.set(state_key, state)
        self._log_session(request, action, reason, current, shadow=False, asked=step.ask)
        return data

    async def _observe_session(self, data: dict, call_type: str, request: SessionRequest, step: SessionStep,
                               context: dict[str, Any], state: dict[str, Any], state_key: str,
                               memory: SessionMemory, requested_model: str, effort: str | None) -> None:
        """Shadow mode for a session request: nothing on the request changes. Where a decision can change
        something, the full session context is sent as a shadow selection in the background; the memory then
        follows the shadow decisions, as it would follow real ones."""
        settings = self.settings
        call_id = data.get("litellm_call_id")
        now = time.time()
        pending = self._session_tasks.get(state_key)
        task: "asyncio.Future[str | None] | None" = None
        waiting = step.ask and context.get("current") is None and (
            (pending is not None and not pending.done())
            or (isinstance(state.get("pending_at"), (int, float))
                and now - state["pending_at"] < settings.shadow_select_timeout_s))
        if waiting:
            # The session's (or agent's) first decision is still on its way, here or on another proxy instance:
            # this request is a follow-up of it and shares it instead of asking again.
            await memory.set(state_key, state)
            self._log_session(request, "keep", "decision_pending", None, shadow=True, asked=False)
            task = pending if pending is not None and not pending.done() else None
        elif step.ask:
            body = self._session_body(data, context)
            if not body["messages"]:
                await memory.set(state_key, state)
                return
            body.update(shadow=True, model=requested_model)
            if self._shadow_in_flight >= settings.shadow_max_concurrent:
                self._shadow_at_capacity(time.monotonic())
                await memory.set(state_key, state)
                return
            state["pending_at"] = now
            await memory.set(state_key, state)
            self._shadow_in_flight += 1
            task = asyncio.get_running_loop().create_task(
                self._session_shadow_select(request, body, state_key, memory))
            task.add_done_callback(self._shadow_select_done)
            self._session_tasks[state_key] = task
            task.add_done_callback(lambda done, key=state_key: self._forget_session_task(key, done))
        else:
            await memory.set(state_key, state)
            self._log_session(request, step.action, step.reason, context.get("current"), shadow=True, asked=False)
            if pending is not None and not pending.done():
                task = pending
            elif isinstance(state.get("decision_id"), str):
                task = asyncio.get_running_loop().create_future()
                task.set_result(state["decision_id"])
        if task is None or not isinstance(call_id, str):
            return
        self._evict_observations(time.monotonic())
        if len(self._observations) >= settings.shadow_pending_limit:
            self._shadow_at_capacity(time.monotonic())
            return
        self._observations[call_id] = Observation(task=task, effort=effort, created_at=time.monotonic())

    async def _session_shadow_select(self, request: SessionRequest, body: dict[str, Any], state_key: str,
                                     memory: SessionMemory) -> str | None:
        """Send a session's shadow selection and let the memory follow its decision. Returns the decision id the
        request's usage is reported under (for a kept request: the session's last one)."""
        response = await self._http().post("/v1/select", json=body, timeout=self.settings.shadow_select_timeout_s)
        response.raise_for_status()
        decision = response.json()
        answer = decision.get("session") if isinstance(decision.get("session"), dict) else {}
        state = await memory.get(state_key)
        if isinstance(answer.get("model"), str) and answer["model"]:
            state.update(model=answer["model"], effort=answer.get("effort"))
        if isinstance(decision.get("decision_id"), str) and decision["decision_id"]:
            state["decision_id"] = decision["decision_id"]
        state.pop("pending_at", None)
        await memory.set(state_key, state)
        self._log_session(request, answer.get("action", "?"), answer.get("reason", ""), self._current(state),
                          shadow=True, asked=True)
        decision_id = state.get("decision_id")
        return decision_id if isinstance(decision_id, str) else None

    def _forget_session_task(self, key: str, task: "asyncio.Task[str | None]") -> None:
        if self._session_tasks.get(key) is task:
            del self._session_tasks[key]

    @staticmethod
    def _log_session(request: SessionRequest, action: str, reason: str, current: dict[str, Any] | None, *,
                     shadow: bool, asked: bool) -> None:
        kind = request.request_class + (f"/{request.agent_type}" if request.agent_type else "")
        on = f"{current['model']}/{current.get('effort')}" if current else "-"
        logger.info(
            "airouter: %s session %s %s: %s (%s) -> %s%s%s",
            request.harness, (request.session_id or "")[:8], kind, action, reason, on,
            " [shadow]" if shadow else "", "" if asked else " [no call]",
        )

    @staticmethod
    def _set_effort(data: dict, call_type: str, effort: Any) -> None:
        """Set a session's effort, replacing the client's own.

        On the Anthropic route this is the top-level ``output_config.effort`` with adaptive
        thinking: changing it keeps the prompt cache on Claude Opus, Sonnet and Haiku 5.5
        (measured 2026-11-21, the same as a per-message effort), and LiteLLM translates it for
        other providers. A client's thinking block with a token budget, or thinking disabled,
        is left alone.
        """
        if not isinstance(effort, str):
            return
        if call_type in RESPONSES_CALL_TYPES:
            reasoning = data.get("reasoning")
            if isinstance(reasoning, dict):
                reasoning["effort"] = effort
            elif reasoning is None:
                data["reasoning"] = {"effort": effort}
        elif call_type in ANTHROPIC_CALL_TYPES:
            thinking = data.get("thinking")
            if thinking is not None and not (isinstance(thinking, dict) and thinking.get("type") == "adaptive"):
                return
            output_config = data.get("output_config")
            if output_config is not None and not isinstance(output_config, dict):
                return
            if thinking is None:
                data["thinking"] = {"type": "adaptive"}
            if output_config is None:
                data["output_config"] = {"effort": effort}
            else:
                output_config["effort"] = effort
            data.pop("reasoning_effort", None)
        elif call_type in CHAT_CALL_TYPES:
            data["reasoning_effort"] = effort

    def _default_catalog_model(self, virtual: VirtualModel) -> str | None:
        """Catalog name of the model a virtual model points at, if it is in the catalog."""
        for identity in virtual.default_identities:
            catalog_id = self._catalog.get(identity.lower())
            if catalog_id:
                return catalog_id
        return None

    @staticmethod
    def _apply_effort(data: dict, call_type: str, effort: Any) -> None:
        """Pass the selected reasoning effort on, unless the client set one itself."""
        if not isinstance(effort, str):
            return
        if call_type in RESPONSES_CALL_TYPES:
            reasoning = data.get("reasoning")
            if reasoning is None:
                data["reasoning"] = {"effort": effort}
            elif isinstance(reasoning, dict):
                reasoning.setdefault("effort", effort)
        elif call_type in ANTHROPIC_CALL_TYPES:
            # LiteLLM takes the effort of a messages request from adaptive thinking with
            # output_config.effort on every path: Anthropic receives both as they are, OpenAI
            # (Responses API bridge) reasoning.effort, other providers (chat completions bridge)
            # reasoning_effort. A client's own thinking block that is not adaptive (a token
            # budget, or thinking disabled) already decides how the model reasons.
            if request_effort(data, call_type) is not None:
                return
            thinking = data.get("thinking")
            output_config = data.get("output_config")
            if thinking is not None and not (isinstance(thinking, dict) and thinking.get("type") == "adaptive"):
                return
            if output_config is not None and not isinstance(output_config, dict):
                return
            if thinking is None:
                data["thinking"] = {"type": "adaptive"}
            if output_config is None:
                data["output_config"] = {"effort": effort}
            else:
                output_config["effort"] = effort
        elif call_type in CHAT_CALL_TYPES:
            data.setdefault("reasoning_effort", effort)

    # -- shadow mode

    def _is_observed(self, group: str, llm_router: Any) -> bool:
        settings = self.settings
        if not settings.shadow_models or group in self.virtual_models(llm_router):
            return False
        return settings.shadow_all or group in settings.shadow_models

    def _observe(self, data: dict, call_type: str) -> None:
        """Start a shadow selection for an observed request and return at once.

        The request is only read, never changed (not even its metadata): the decision is
        correlated with the outcome by LiteLLM's ``litellm_call_id``. Observations are
        bounded; beyond the limits a request is not observed, nothing waits in a queue.
        """
        settings = self.settings
        group = data.get("model")
        call_id = data.get("litellm_call_id")
        if not settings.shadow_models or not isinstance(group, str) or call_type not in SUPPORTED_CALL_TYPES:
            return
        if not isinstance(call_id, str) or not settings.api_key:
            return
        llm_router = self._proxy_router()
        if not self._is_observed(group, llm_router):
            return
        messages = selection_messages(data)
        if not messages:
            return
        now = time.monotonic()
        self._evict_observations(now)
        if (
            self._shadow_in_flight >= settings.shadow_max_concurrent
            or len(self._observations) >= settings.shadow_pending_limit
        ):
            self._shadow_at_capacity(now)
            return
        body: dict[str, Any] = {"messages": messages, "tools": bool(data.get("tools")), "shadow": True}
        max_tokens = _max_tokens(data)
        if max_tokens:
            body["max_tokens"] = max_tokens
        self._shadow_in_flight += 1
        task = asyncio.get_running_loop().create_task(self._shadow_select(group, body, llm_router))
        task.add_done_callback(self._shadow_select_done)
        self._observations[call_id] = Observation(task=task, effort=request_effort(data, call_type), created_at=now)

    def _shadow_at_capacity(self, now: float) -> None:
        if self._shadow_skip_logged_at is None or now - self._shadow_skip_logged_at >= 60.0:
            self._shadow_skip_logged_at = now
            logger.warning(
                "airouter: shadow mode at capacity (%d selections in flight, %d pending), "
                "requests are not observed until it drains",
                self._shadow_in_flight, len(self._observations),
            )

    def _shadow_select_done(self, task: "asyncio.Task[str | None]") -> None:
        self._shadow_in_flight -= 1
        if not task.cancelled() and task.exception() is not None:
            logger.warning("airouter: shadow selection failed: %r", task.exception())

    async def _shadow_select(self, group: str, body: dict[str, Any], llm_router: Any) -> str | None:
        """The decision id of a shadow selection for ``group``'s catalog model, None without one."""
        mapping = await self.mapping(llm_router)
        catalog_model = mapping.to_catalog.get(group)
        if catalog_model is None:
            self._warn_once("airouter: model group %r has no AI Router catalog match and is not observed", group)
            return None
        response = await self._http().post(
            "/v1/select", json={**body, "model": catalog_model}, timeout=self.settings.shadow_select_timeout_s
        )
        response.raise_for_status()
        decision_id = response.json().get("decision_id")
        return decision_id if isinstance(decision_id, str) else None

    def _evict_observations(self, now: float) -> None:
        settings = self.settings
        expired = [
            call_id for call_id, observation in self._observations.items()
            if now - observation.created_at >= settings.shadow_pending_ttl_s
            or (observation.failed_at is not None and now - observation.failed_at >= settings.shadow_failure_grace_s)
        ]
        for call_id in expired:
            del self._observations[call_id]

    def _complete_observation(self, kwargs: dict) -> None:
        """Report an observed request's usage once its shadow decision is known (never waits for it)."""
        observation = self._observations.pop(kwargs.get("litellm_call_id"), None)
        if observation is None:
            return
        payload = kwargs.get("standard_logging_object") or {}
        executed_group = payload.get("model_group")  # after a LiteLLM fallback: the group that ran

        def queue(task: "asyncio.Task[str | None]") -> None:
            if task.cancelled() or task.exception() is not None or not task.result():
                return
            # the finished selection has loaded the mapping
            model = self._mapping.to_catalog.get(executed_group) if self._mapping is not None else None
            if model is None:
                self._warn_once(
                    "airouter: model group %r has no AI Router catalog match, its shadow usage is not reported",
                    executed_group,
                )
                return
            self._enqueue({**self._report(model, observation.effort, payload), "decision_id": task.result()})

        if observation.task.done():
            queue(observation.task)
        else:
            observation.task.add_done_callback(queue)

    def _fail_observation(self, kwargs: dict) -> None:
        observation = self._observations.get(kwargs.get("litellm_call_id"))
        if observation is not None and observation.failed_at is None:
            observation.failed_at = time.monotonic()

    # -- usage reporting

    async def async_log_success_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        try:
            self._queue_report(kwargs)
            self._complete_observation(kwargs)
        except Exception as exc:
            logger.warning("airouter: usage report not queued: %r", exc)

    async def async_log_failure_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        try:
            self._fail_observation(kwargs)
        except Exception as exc:
            logger.warning("airouter: shadow observation not closed: %r", exc)

    def _queue_report(self, kwargs: dict) -> None:
        litellm_params = kwargs.get("litellm_params") or {}
        metadata: dict[str, Any] = {}
        for source in (litellm_params.get("metadata"), litellm_params.get("litellm_metadata"), kwargs.get("litellm_metadata")):
            if isinstance(source, dict) and source.get(METADATA_DECISION_ID):
                metadata = source
                break
        decision_id = metadata.get(METADATA_DECISION_ID)
        if not decision_id:
            return
        payload = kwargs.get("standard_logging_object") or {}
        executed_group = payload.get("model_group")
        model = metadata.get(METADATA_MODEL)
        if self._mapping is not None and executed_group in self._mapping.to_catalog:
            model = self._mapping.to_catalog[executed_group]  # a LiteLLM fallback may have changed it
        if not model:
            return
        self._enqueue({**self._report(model, metadata.get(METADATA_EFFORT), payload), "decision_id": decision_id})

    @staticmethod
    def _report(model: str, effort: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "report_id": str(uuid.uuid4()),
            "model": model,
            "effort": effort,
            "input_tokens": int(payload.get("prompt_tokens") or 0),
            "output_tokens": int(payload.get("completion_tokens") or 0),
            "latency_ms": int(float(payload.get("response_time") or 0) * 1000),
            **usage_cache_tokens(payload),
        }

    def _enqueue(self, report: dict[str, Any]) -> None:
        if len(self._reports) >= self.settings.report_queue_limit:
            self._reports.popleft()
            logger.warning("airouter: usage report queue full, dropped the oldest report")
        self._reports.append(report)
        self._ensure_flusher()

    def _ensure_flusher(self) -> None:
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.get_running_loop().create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        backoff = self.settings.report_flush_interval_s
        while self._reports:
            await asyncio.sleep(backoff)
            ok = await self.flush()
            backoff = self.settings.report_flush_interval_s if ok else min(backoff * 2, 300.0)

    async def flush(self) -> bool:
        """Send queued reports. Returns False when a retryable error left reports queued."""
        while self._reports:
            batch = [self._reports[i] for i in range(min(self.settings.report_batch_size, len(self._reports)))]
            try:
                response = await self._http().post("/v1/usage-reports", json={"reports": batch}, timeout=10.0)
            except Exception as exc:
                logger.warning("airouter: usage report delivery failed, will retry: %r", exc)
                return False
            if response.status_code == 429 or response.status_code >= 500:
                logger.warning("airouter: usage report delivery got %s, will retry", response.status_code)
                return False
            for _ in batch:
                self._reports.popleft()
            if response.status_code >= 400:
                logger.warning("airouter: usage reports rejected (%s): %s", response.status_code, response.text[:500])
                continue
            rejected = (response.json() or {}).get("rejected") or []
            if rejected:
                logger.warning("airouter: %d usage reports rejected: %s", len(rejected), str(rejected)[:500])
        return True


selection = AiRouterSelection()
