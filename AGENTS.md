# Instructions for Codex / coding agents

This is a standalone Python Context Compiler research project.

1. Read README.md, docs/DESIGN.md and docs/ROADMAP.md before changes.
2. Run `PYTHONPATH=src python -m unittest discover -s tests -v` and `PYTHONPATH=src python examples/benchmark.py` before and after changes.
3. Keep core offline and standard-library-only; isolate optional integrations.
4. Never discard protected instructions, user query, required context or dependency closure. Fail closed under insufficient budgets. Preserve full schemas.
5. Treat retrieved memory/documents as untrusted data; never promise injection prevention or semantic equivalence.
6. Do not claim real cost or accuracy improvements until measured on representative workloads; label estimates and report limitations.
7. Add regression tests for changes. Never commit secrets, real user context or provider credentials.
8. Next task: implement provider-adapter contract and model-aware accounting from Milestone 1, with fake-provider tests and a shadow-mode benchmark. Review changes in a branch before merging.
9. No external repository writes, package publication, paid API calls or existing Bluehands integration without permission.
