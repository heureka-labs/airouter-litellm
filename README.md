# airouter-litellm

[AI Router](https://airouter.io) model selection for your [LiteLLM proxy](https://docs.litellm.ai/docs/simple_proxy).

Your applications send requests to a virtual model, for example `airouter-auto`. Before
LiteLLM routes such a request, this callback asks the AI Router which of your models fits
the prompt best for quality, cost and latency, and sends the request to that deployment.

- **As many virtual models as you need.** Each one has its own default model, its own
  candidate models and its own weighting of quality, cost and latency: a few profiles
  for different use cases, or one per project with the project's model setup.

- **Your gateway stays in charge.** Provider keys, deployments, budgets, rate limits and
  spend tracking stay in LiteLLM. The completion runs on your own provider accounts.
- **Any provider, any client format.** Works for `/v1/chat/completions` (including
  streaming), `/v1/messages` (Anthropic format) and `/v1/responses`, whatever runs
  behind your deployments.
- **Never blocks a request.** If the AI Router is unreachable, slower than the timeout,
  has no evidence for the prompt or returns an error, the request runs on your default
  model.
- **Respects your access rules.** Only models the calling key and its team may use are
  considered.
- **Usage shows up in your AI Router dashboard.** Token usage of every routed call is
  reported in the background, outside the request path.

## Requirements

- LiteLLM proxy 1.104 or later (tested with 1.104.0), Python 3.10 or later.
- An AI Router organization with a plan that includes the Decision API, and an API key
  of that organization.

## Installation

Choose one of the two ways.

### Option A: single file next to your config

LiteLLM loads callback modules from the directory of its `config.yaml`. Download
[`airouter_litellm.py`](airouter_litellm.py) and put it there. Its only dependency,
`httpx`, ships with LiteLLM.

```bash
curl -fsSLO https://raw.githubusercontent.com/heureka-labs/airouter-litellm/main/airouter_litellm.py
```

With Docker, mount both files into the container:

```bash
docker run -d -p 4000:4000 \
  -v $(pwd)/config.yaml:/app/config.yaml \
  -v $(pwd)/airouter_litellm.py:/app/airouter_litellm.py \
  -e AIROUTER_API_KEY=... \
  ghcr.io/berriai/litellm:<version> --config /app/config.yaml
```

### Option B: Python package

Install into the environment the proxy runs in, or into your own image based on the
LiteLLM image:

```bash
pip install "git+https://github.com/heureka-labs/airouter-litellm@v0.4.1"
```

```dockerfile
FROM ghcr.io/berriai/litellm:<version>
RUN pip install "git+https://github.com/heureka-labs/airouter-litellm@v0.4.1"
```

## Configuration

**1. Add virtual models.** A virtual model is a regular model entry with an `airouter`
block in its `model_info`. Point it at the model you rely on today for that kind of
work, the one you trust to solve the requests, typically a frontier model. It answers
whenever the AI Router does not decide, so a request without a decision is handled
exactly as before. The AI Router moves a request to another model only when it has
evidence that this model fits:

```yaml
model_list:
  # Quality first, choosing between two of your models
  - model_name: auto-quality
    litellm_params:
      model: azure/my-gpt-5-2-deployment
      api_base: https://my-resource.openai.azure.com
      api_key: os.environ/AZURE_API_KEY
    model_info:
      base_model: azure/gpt-5.2
      airouter:
        models: [gpt-5-2-eu, gemini-flash]
        weighting: {quality: 3, costs: 1, latency: 0.5}

  # One project with its own model setup and your organization's weighting
  - model_name: project-support-bot
    litellm_params:
      model: azure/my-gpt-5-mini-deployment
      api_base: https://my-resource.openai.azure.com
      api_key: os.environ/AZURE_API_KEY
    model_info:
      base_model: azure/gpt-5-mini
      airouter:
        models: [gpt-5-mini-eu, gemini-flash-lite]

  # ... your other deployments, unchanged
```

The `airouter` block:

| Key | Default | Meaning |
| --- | --- | --- |
| `models` | all models | `model_name`s of this proxy the AI Router may choose from. The calling key and team must also be allowed to use a model. |
| `weighting` | your AI Router organization's preferences | Boost factors `quality`, `costs` and `latency`, all three, each a non-negative number. Higher means that dimension counts more. |

`airouter: true` makes an entry a virtual model with all models and your organization's
weighting. The entry named `airouter-auto` (or the name in `AIROUTER_VIRTUAL_MODEL`) is
a virtual model of that kind even without the block, so configurations of version 0.1
keep working; `airouter: false` switches it off. Virtual models are never candidates of
other virtual models. A virtual model with an invalid block is not routed: its requests
go to its default model and the proxy logs the reason once at `ERROR` level.

Who may use which virtual model is regular LiteLLM model access: give a project's team or
keys access to the project's virtual model and to its candidate models.

**2. Register the callback:**

```yaml
litellm_settings:
  callbacks: airouter_litellm.selection
```

If you already have callbacks, add it to the list:
`callbacks: ["airouter_litellm.selection", "langfuse"]`.

**3. Set the environment and restart the proxy:**

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `AIROUTER_API_KEY` | yes | | API key of your AI Router organization |
| `AIROUTER_VIRTUAL_MODEL` | no | `airouter-auto` | Name of the entry that is a virtual model even without an `airouter` block |
| `AIROUTER_SELECT_TIMEOUT_MS` | no | `2000` | Time budget for the whole selection step; when exceeded, the default model answers |
| `AIROUTER_MODEL_MAP` | no | | JSON object from AI Router model name to your model name, e.g. `{"claude-4-5-sonnet": "vertex-sonnet"}` |
| `AIROUTER_EXCLUDE_MODELS` | no | | Comma-separated model names that must never be selected |
| `AIROUTER_SHADOW_MODELS` | no | | Comma-separated model names observed in [shadow mode](#shadow-mode), or `*` for every model that maps to the AI Router catalog. Empty: shadow mode is off |
| `AIROUTER_LOG_LEVEL` | no | | `INFO` logs every selection, `WARNING` only problems |
| `AIROUTER_BASE_URL` | no | `https://api.airouter.io` | API endpoint |

**4. Use it.** Point applications, or a team's default model, at a virtual model.
Requests to any other model are not touched, so a workload that needs a fixed model
simply calls that model by its name.

## Model mapping

The AI Router knows models by catalog name (`gpt-5-mini`, `gemini-3.5-flash`, ...),
your proxy by your `model_name`. The callback matches them automatically. For each of
your model groups it compares, in this order, the `model_name`, `model_info.base_model`
and `litellm_params.model` with the AI Router catalog, after removing provider prefixes
(`azure/`, `vertex_ai/`, `bedrock/us.anthropic.`) and version suffixes (`@20250929`,
`-v1:0`).

- Deployments with custom names, typical on Azure, need `model_info.base_model`. LiteLLM
  uses the same field for cost tracking.
- The proxy's model list is re-read every minute, so models added later are matched
  without a restart.
- Several deployments of the same model under one `model_name` (for example two regions)
  are fine: the callback selects the model group, LiteLLM balances the deployments.
- A model group without a match is never selected and is logged once:

  ```
  airouter: model group 'vertex-sonnet' has no AI Router catalog match and is never selected; ...
  ```

  Map it with `AIROUTER_MODEL_MAP`, exclude it with `AIROUTER_EXCLUDE_MODELS`, or ask
  [support@airouter.io](mailto:support@airouter.io) to add the model to the catalog,
  for example a self-hosted model.

## Shadow mode

Shadow mode lets you see what the AI Router would do with your live traffic before it
changes anything. Requests to the models listed in `AIROUTER_SHADOW_MODELS` (or to every
model with a catalog match, with `*`) are observed:

- The request is not changed in any way, not even its metadata. It runs on the model
  the client asked for, with LiteLLM's own fallbacks.
- In the background the AI Router ranks the request as it would for routing and records
  its decision as a shadow decision. The request never waits for it: an AI Router that
  is slow, down or rejects the call changes nothing about the request.
- After the call, its usage is reported against that decision, with the model that
  actually answered (after a LiteLLM fallback, the fallback) and the reasoning effort
  the client sent.
- The pilot report (`GET /v1/pilot-report` of the AI Router API) compares what ran with
  what the AI Router would have chosen, per request, with the alternative's own predicted
  output length. Shadow decisions are not routed usage and do not count toward billing.

Requirements: an AI Router organization on the pilot plan (other plans record the
decisions but store no ranking for the report). Virtual models are never observed; they
route as before. A model without a catalog match is not observed (logged once).

Reported effort per request format: `reasoning_effort` (chat completions),
`reasoning.effort` (Responses API), `output_config.effort` or `reasoning_effort`
(Anthropic `/v1/messages`). A request without one, including budget-style thinking
(`thinking: {"type": "enabled", "budget_tokens": ...}`), reports no effort, and the AI
Router applies the provider's default for that model.

Observation is bounded: at most 16 shadow selections run at once and at most 10,000
requests wait for their outcome (entries expire after 15 minutes). Beyond that, requests
are not observed (no queueing), and a warning is logged at most once a minute. Each
shadow selection may take up to 30 seconds.

## Claude Code

Claude Code keeps its conversation in Anthropic's prompt cache. A model change throws that
cache away (the next request reads the whole history uncached); an effort change keeps it.
So Claude Code traffic is not routed request by request but per session:

- **Recognition.** A request is Claude Code's when its user agent starts with
  `claude-cli/` or it carries Claude Code's gateway hint headers (`x-claude-code-*`). The
  request format plays no part: an Anthropic-format request of any other client is a
  normal request, without provider restriction. A Claude Code session considers only
  Anthropic models (the AI Router's default for the harness `claude-code`).
- **Hint headers needed.** Start Claude Code with `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`.
  Without them a request carries no session id; such requests are left unchanged and
  not observed (logged once).
- **One decision where it can change something.** The callback keeps a small memory per
  session and per subagent in the `cache` LiteLLM hands to callbacks (shared between proxy
  instances when the proxy is configured with Redis; kept 24 hours): the model and effort
  in use, the last prompt id, the time of the last request, the last decision id, whether
  the last request was a compaction, and the model Claude Code asked for first. The AI
  Router is asked only at these points:

  | Request | Decision |
  | --- | --- |
  | First request of a session | model and effort (only models close to the best on hard coding work) |
  | New user prompt (new prompt id) | effort, on the session's model |
  | First request of a subagent or workflow agent | the agent's own model and effort |
  | First main request after a compaction | model and effort |
  | Request after the prompt cache expired (5 minutes, or 1 hour when the request asks for it) | model and effort |
  | Tool follow-up, later requests of an agent, fork, compaction request | no call: model and effort from the memory |
  | Auxiliary request (session title, prompt suggestion, classifier) | no call, never changed |

  Claude Code does not mark every first request after a compaction (not after a headless
  `--resume`), so the callback also counts the next main request after a compaction
  request as one.
- **Routing.** When Claude Code calls a virtual model (for example
  `ANTHROPIC_MODEL=claude-code-auto`), every request of the session gets the session's
  model and effort, the tool follow-ups as well. The effort is set as `output_config.effort`
  with adaptive thinking, replacing Claude Code's own; changing it keeps the cache on
  Claude Opus, Sonnet and Haiku 5.5. A request with a thinking token budget or with
  thinking disabled keeps its thinking settings.
- **Shadow mode.** Requests to observed models are never changed. The full session context
  goes to the AI Router as a shadow selection in the background, and the memory follows
  the shadow decisions as it would follow real ones, so the pilot report shows what the
  session would have run on.
- **Usage.** Every call is reported under the session's (or agent's) last decision, with
  the cache read and cache write tokens of the call.

Claude Code settings (`~/.claude/settings.json`) for a proxy at `https://litellm.example.com`
that authenticates with a LiteLLM key, while Claude Code keeps its own Anthropic login:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://litellm.example.com",
    "ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer sk-...",
    "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1"
  }
}
```

## What is sent to the AI Router

- Per routed request: the text content of the messages (system, user, assistant and
  tool text; images and files are left out), the names of the candidate models, the
  virtual model's weighting if it sets one, whether tools are present, and `max_tokens`
  if set.
- Per executed call: decision id, model name, input and output token counts from the
  provider's usage, and latency.
- Per request observed in shadow mode: the same message text as for a routed request,
  the catalog name of the requested model, whether tools are present and `max_tokens`;
  after the call its usage as above plus the reasoning effort the client sent.
- Per Claude Code request where a decision can change something: as for a routed or
  observed request, plus the session context: session, agent and prompt ids, request
  class, agent type, compaction flags, the age of the session's cache and its TTL, and the
  model and effort the session runs on. Usage reports carry cache read and write tokens.
- Nothing about requests to other models, and never provider keys.

## Verify

Start the proxy with `AIROUTER_LOG_LEVEL=INFO` and send a request:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_KEY" -H "Content-Type: application/json" \
  -d '{"model": "auto-quality", "messages": [{"role": "user", "content": "Hello"}]}'
```

The proxy log shows the decision:

```
airouter_litellm INFO airouter: auto-quality -> gemini-flash (gemini-3.5-flash) in 420 ms
```

`selection skipped` lines name the reason when the default model answered instead.
Routed calls appear in the AI Router dashboard.

## Behaviour details

- **Reasoning effort.** If the AI Router selects an effort level, it is passed on as
  `reasoning_effort` (chat) or `reasoning.effort` (Responses API), unless the client set
  one itself. Anthropic-format requests (`/v1/messages`) get adaptive thinking with
  `output_config.effort`, the form LiteLLM reads on that route: Anthropic receives it as
  is, OpenAI models receive it as `reasoning.effort`, other providers as
  `reasoning_effort`. A client's own effort there (`output_config.effort` or
  `reasoning_effort`), or its own thinking block with a token budget or thinking disabled,
  is left as it is. Usage reports carry the effort that was actually sent, so the AI
  Router can tell which stage ran.
- **Which virtual model was called.** The rewrite replaces the requested model, so the
  callback adds `airouter_virtual_model` to the request metadata, where other LiteLLM
  callbacks can read it.
- **Fallbacks.** If LiteLLM falls back to another model after the selection, usage is
  reported for the model that actually answered, in routing and in shadow mode.
- **Delivery of usage reports.** Reports are sent in batches every few seconds and
  retried on network errors, HTTP 429 and 5xx. They are kept in memory only, so reports
  still queued when the proxy stops are lost.

## Development

```bash
pip install -e '.[test]'
pytest                                   # unit tests with LiteLLM's real access checks
tests/e2e/run_e2e.sh "$VIRTUAL_ENV/bin"  # real proxy, mock deployments, fake AI Router
```

## License

[Apache License 2.0](LICENSE)
