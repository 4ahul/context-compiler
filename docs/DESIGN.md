# Architecture v0.1

## Problem
LLM applications send instructions, tool descriptions, evidence and memory on each request. Selection should be measurable, explicit and auditable. Simple truncation can discard mandatory constraints and dependencies.

## Compiler pipeline
1. Validate manifest and unique IDs.
2. Resolve dependency graph and reject missing references and cycles.
3. Protect all instruction items, explicitly required roots and their closure.
4. Render and count complete serialized payload. Fail closed if required context cannot fit.
5. Rank optional evidence/tools by BM25 relevance to the query times priority, breaking ties by ID. Words are camelCase-split, casefolded and lightly stemmed; query stopwords, URLs and e-mail addresses are dropped; a tool's name counts twice. Tool text is names, descriptions and property names only, so JSON keywords (`type`, `object`, `required`) never count and a tool scores the same in every provider shape.
6. Admit a candidate and its transitive dependencies together only if the resulting payload fits.
7. Render in original manifest order and report decisions.

## Design decisions
- Python package, no runtime dependencies, provider-neutral core. No network.
- Data objects and caller-defined token counter are the public API.
- Tool identifiers and dependencies are developer-declared, not inferred.
- No automatic instruction compression. Protected context is immutable in meaning and literal text at compilation; downstream models may still disregard it.
- Optional items are explicitly eligible for pruning. A relevance heuristic cannot determine that an action is safe.
- Output does not persist model conversation state: memory items are evidence strings, not preserved native tool-call transcripts.
- Greedy selection is not globally optimal. Each admission test counts the full serialized payload. With the built-in byte counters and adapters (payload count only grows as items are added), runs of candidates are admitted in doubling batches, which gives the same result as one-by-one greedy (property-tested) with far fewer counts. Rejections are still tested singly, so tight budgets over large catalogs cost one full count per rejected candidate.
- Data is not an authorization boundary. Applications must validate authorization, side effects and tool inputs separately.

## Provider adapters (v0.2)
- An adapter renders the generic compilation into a provider request body; the compiler counts that body, so the budget applies to what is sent (minus provider framing the counter cannot see).
- Adapters are plain dict transforms, no SDKs or network. Native-shape tools pass through untouched; cross-shape conversion copies the JSON schema whole and drops only non-model metadata (e.g. MCP annotations stay in `Compilation.tools`, not in the request).
- `request()` refuses a compilation made for another provider, so budget guarantees cannot silently drift.
- Reconciliation compares the local estimate with provider-reported usage; it calibrates, it does not prove cost savings.
- Every function tool is validated even when already in native shape; built-in tools reach only their own provider.
- A `Compilation` carries a digest of its messages and tools; `request()` refuses one edited after compile, and blocks request settings that add context (`instructions`, `functions`, `mcp_servers`, ...).
- The dependency graph is walked iteratively, so validity never depends on depth or manifest order. Hostile nesting elsewhere raises `InvalidContext`.
- Shadow mode compiles twice (all items required, then the real budget) and never raises on budget failure, so production traffic is unaffected.
