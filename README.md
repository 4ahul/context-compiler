# Context Compiler

**v0.2.0 · research prototype · Apache-2.0**

A Python SDK for auditable, dependency-aware LLM context selection. Reduce unnecessary input while keeping declared mandatory instructions, query, required items and their transitive dependencies intact. No LLM call is required for compilation.

## Install

Python 3.10+. Distribution name `ctxcompiler`, import name `contextcompiler`. `pip install ctxcompiler` (optional tokenizer: `pip install "ctxcompiler[tiktoken]"`).

From source:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/benchmark.py
contextcompiler examples/billing.json
contextcompiler examples/billing.json --provider anthropic-messages   # or openai-chat / openai-responses
```

On Windows PowerShell activate using `.venv\Scripts\Activate.ps1`. The core has no runtime package dependencies. To run without installing: `PYTHONPATH=src python -m unittest discover -s tests -v` (on PowerShell set `$env:PYTHONPATH="src"`).

## API

```python
from contextcompiler import Compiler, ContextItem

result = Compiler().compile(
    system_prompt="Never spend credits without approval.",
    query="Validate credits before building an app.",
    items=[
        ContextItem("policy", "instruction", "Validate credits before paid work."),
        ContextItem("credits", "tool", {
            "type": "function",
            "function": {
                "name": "validate_credits",
                "description": "Validate available credits",
                "parameters": {"type": "object", "properties": {}}
            }
        }, depends_on=("policy",), required=True),
        ContextItem("calendar", "tool", {"type": "function", "function": {
            "name": "calendar_list", "description": "List calendar events",
            "parameters": {"type": "object"}
        }}),
    ],
    token_budget=500,
)
print(result.as_payload())
print(result.decisions)
```

Without an adapter, the payload is a generic Chat Completions-style message list with full tool dictionaries. The SDK never calls providers or executes tools. Mark all necessary tools and facts as `required=True` if they cannot safely be dropped. All instruction items are mandatory by design.

## Provider adapters (model-aware accounting)

Pass an adapter so the budget is enforced on the exact provider request body, then build the request:

```python
from contextcompiler import AnthropicMessages, Compiler, OpenAIChat, reconcile

adapter = AnthropicMessages()          # or OpenAIChat(), OpenAIResponses()
result = Compiler(adapter=adapter).compile(system_prompt=..., query=..., items=items, token_budget=8000)
request = adapter.request(result, model="claude-opus-5-6", max_output_tokens=16000)
# send `request` with your own client, then reconcile estimate vs provider-reported usage:
usage = adapter.usage(response_dict)   # SDK objects: response.model_dump()
print(reconcile(result, usage, max_output_tokens=16000))
```

- `OpenAIChat` targets Chat Completions, `OpenAIResponses` the Responses API, `AnthropicMessages` the Messages API. Each instruction stays a separate system message/block; documents and memory stay user-role data.
- Tools may be given in OpenAI (Chat or Responses), Anthropic or MCP shape. Every function tool is validated (name matching `^[a-zA-Z0-9_-]{1,64}$`, dict schema); native shapes then pass through unchanged and others are converted with the JSON schema copied whole (converted Responses tools get an explicit `strict`, default `false`). Provider built-in tools reach only their own provider (dated Anthropic server tools such as `web_search_20260318`; undated OpenAI built-ins such as `web_search`). Unrecognized shapes and duplicate tool names raise `InvalidContext`.
- `AnthropicMessages` omits an empty system prompt and raises `InvalidContext` for whitespace-only text, which the Messages API rejects.
- `request(**settings)` adds settings such as `temperature`, but rejects keys that would add unbudgeted context or override compiled content (`messages`, `input`, `system`, `tools`, `model`, the max-tokens key; Chat `functions`/`max_tokens`; Responses `instructions`/`previous_response_id`/`conversation`/`prompt`; Anthropic `mcp_servers`). A `Compilation` edited after `compile()` is refused.
- `Usage` splits uncached input, cache reads, cache writes and output. `reconcile` reports estimate error, `estimate_ratio` (actual / estimated, includes provider framing overhead), estimated tool-definition tokens and output versus reserved `max_output_tokens`.
- Choose `token_budget` as the model's context window minus `max_output_tokens`, with margin from observed `estimate_ratio`.
- Custom adapters implement the `Adapter` protocol: `name`, `format(messages, tools)`, `request(...)`, `usage(response)`.

## MCP tools

```python
from contextcompiler import from_mcp_tools
items += from_mcp_tools(tools_list_result, server="billing", required=["validate_credits"])
```

Accepts an MCP `tools/list` result or its `tools` array. Keeps each tool dict whole (`inputSchema`, annotations, ...), item IDs become `server/name`, the provider-facing tool name stays the MCP name. Metadata only: nothing is executed or connected.

**MCP servers are untrusted input.** Tool names, descriptions and schemas are sent to the model as tool definitions, which providers treat as privileged context, so a malicious server can try to steer the model (tool poisoning). Import only from servers you trust and review their descriptions. Duplicate tool names across servers raise `InvalidContext` instead of letting one tool shadow another.

## Shadow mode

```python
from contextcompiler import shadow
run = shadow(Compiler(adapter=adapter), system_prompt=..., query=..., items=items, token_budget=8000)
request = adapter.request(run.original, model=..., max_output_tokens=...)  # send the ORIGINAL
print(run.report(adapter.usage(response_dict)))  # what compilation would have removed
```

`run.original` contains every item; `run.compiled` is what the compiler would send (or `None` with `run.error` if the budget can't fit — shadow mode never blocks the original). `projected_compiled_input_tokens` extrapolates from the original's measured ratio and is an estimate, not a measurement.

## Guarantees and non-guarantees

- All declared instructions, query and required dependencies are kept, unchanged.
- Tool schemas are kept whole, without rewriting; dependency cycles and missing dependencies are rejected.
- The selected serialized payload (provider request body when an adapter is set) fits the supplied counter's budget or compilation fails.
- Default tokens are **estimated using UTF-8 bytes / 4**; they are not actual provider-billed tokens. Use a custom counter or optional `tiktoken_counter(model)` (requires a separately installed tiktoken package); accounting still needs provider-specific framing and output reserves.
- Optional items are ranked by lexical BM25 relevance (light English stemming, camelCase splitting, stopwords and query URLs/e-mail addresses ignored) times priority. Synonyms, paraphrases, multilingual queries and multi-step plans may be missed. No semantic equivalence or model behavior guarantee.
- Selection quality is measured on a synthetic corpus (`evals/`): held-out recall@5 rose from 0.615 (0.2.2) to 0.705, but paraphrased tasks still reach only 0.500 ([results](https://github.com/4ahul/context-compiler/blob/main/docs/eval-results.json)). Real-workload quality is unmeasured.
- Retrieved documents are plain supplemental user-role data; they can still contain prompt injection. No security boundary is implied.
- The core makes no telemetry, credential use, network requests or model calls (enforced by a static test). The optional `tiktoken_counter` relies on the `tiktoken` package, which may download encoding files on first use.
- Malformed or hostile input (cycles, extreme nesting or dependency depth, NaN, invalid Unicode, non-integer usage counts) raises `InvalidContext` rather than crashing or being silently accepted. `tests/test_security.py` covers injection attempts against every adapter, tool-name shadowing, setting overrides, fuzzing of public entry points, and secret scanning of the repository.
- The benchmark is synthetic and measures estimated payload reduction, not actual costs, model performance or task accuracy. Its shadow section uses a fake provider; those "actual" numbers are not real provider counts.
- Adapter formats follow public API shapes as of v0.2.0 and are tested offline only, not against live provider endpoints.

See [ROADMAP.md](https://github.com/4ahul/context-compiler/blob/main/docs/ROADMAP.md), [DESIGN.md](https://github.com/4ahul/context-compiler/blob/main/docs/DESIGN.md) and [AGENTS.md](https://github.com/4ahul/context-compiler/blob/main/AGENTS.md) for the next development milestone.
