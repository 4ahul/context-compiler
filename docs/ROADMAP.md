# Product roadmap

## Milestone 0 — offline MVP
- [x] Installable Python package and CLI
- [x] Protected instructions and query
- [x] Required tool and evidence items, transitive dependency graph
- [x] Deterministic optional context selection and budget failure
- [x] Decision report, offline unit tests, synthetic benchmark

## Milestone 1 — model-aware accounting and adapters
- [x] Provider-specific adapters for structured tool schema and conversation formats (OpenAI Chat Completions and Responses, Anthropic Messages) and CLI `--provider`.
- [x] Real usage reconciliation; account separately for input, output reservations, caching and tool costs.
- [x] Provider-independent adapter contract tests with a fake provider. Optional tokenizer: tiktoken only; Anthropic has no offline tokenizer, so calibrate with `reconcile`.
- [x] Import MCP tool metadata without executing tools. Preserve complete schemas and map tool IDs.
- [x] Shadow mode: compile but send original input; report selected versus original context.
- [ ] Validate adapters against live provider endpoints (needs owner approval for paid calls).
- [ ] Other provider adapters (Gemini, Bedrock Converse, ...), on demand.

## Milestone 2 — evidence-based selection
- [x] Evaluation corpus of anonymized or synthetic tasks with expected tool/evidence IDs (`evals/`, synthetic; dev/test split).
- [x] Pre-registered lexical baseline and improved lexical ranker, tuned on dev and reported once on test (`docs/eval-*.json`).
- [ ] Configurable semantic ranker (local or opt-in embedding provider).
- [ ] Multi-step dependency retrieval and fallback when required evidence is absent.
- [ ] Compare static full context, lexical compiler and semantic compiler at several budgets.
- [ ] Track tool recall, required evidence retention, task completion, measured token usage and p50/p95 latency. (Recall, evidence completeness, estimated tokens and latency are tracked; task completion needs model runs.)

## Milestone 3 — verified optimization
- [ ] Behavioral contracts and golden task suites with deterministic verifiers.
- [ ] Prompt transformations only for explicitly optional content; compare against original baseline and reject regressions.
- [ ] Cache-preserving layouts where providers support them.
- [ ] Replay reports, regression CI, privacy/security review, thorough docs.
- [ ] Validate on a real app builder workload (e.g. Bluehands) only with owner approval and sanitized data.

## Proposed acceptance criteria (targets, not claims)
- 100% literal retention of declared instructions and required items.
- 100% dependency closure in tested manifests.
- 100% budget adherence under the chosen accounting function.
- At least 30% lower measured input tokens on a pre-registered representative evaluation set.
- Task completion within a pre-agreed non-inferiority margin on that set, with uncertainty reported.
- No unapproved transmission of context, secrets or customer data.

Do not publish to PyPI or push to an existing project without owner approval. Distribution name `ctxcompiler` (`context-compiler` is taken on PyPI by an unrelated project); license Apache-2.0.
