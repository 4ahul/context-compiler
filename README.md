# Context Compiler

**Working title · v0.1.0 · research prototype**

A Python SDK for auditable, dependency-aware LLM context selection. Reduce unnecessary input while keeping declared mandatory instructions, query, required items and their transitive dependencies intact. No LLM call is required for compilation.

## Install locally

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/benchmark.py
contextcompiler examples/billing.json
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

The payload uses a Chat Completions-style message list and passes through full tool dictionaries. Adapt it to the exact provider API; the SDK does not call providers or execute tools. Mark all necessary tools and facts as `required=True` if they cannot safely be dropped. All instruction items are mandatory by design.

## Guarantees and non-guarantees

- All declared instructions, query and required dependencies are kept, unchanged.
- Tool schemas are kept whole, without rewriting; dependency cycles and missing dependencies are rejected.
- The selected serialized payload fits the supplied counter's budget or compilation fails.
- Default tokens are **estimated using UTF-8 bytes / 4**; they are not actual provider-billed tokens. Use a custom counter or optional `tiktoken_counter(model)` (requires a separately installed tiktoken package); accounting still needs provider-specific framing and output reserves.
- Optional items use straightforward lexical overlap and priority; synonyms, multilingual queries and multi-step plans may be missed. No semantic equivalence or model behavior guarantee.
- Retrieved documents are plain supplemental user-role data; they can still contain prompt injection. No security boundary is implied.
- No telemetry, credentials, network requests, or third-party model calls.
- The benchmark is synthetic and measures estimated payload reduction, not actual costs, model performance or task accuracy.
- Project name and distribution availability have not been verified. A license and release policy require owner choice before distribution.

See [ROADMAP.md](docs/ROADMAP.md), [DESIGN.md](docs/DESIGN.md) and [AGENTS.md](AGENTS.md) for the next development milestone.
