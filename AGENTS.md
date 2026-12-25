# Instructions for Codex / coding agents

This is a standalone Python Context Compiler research project.

1. Read README.md, docs/DESIGN.md and docs/ROADMAP.md before changes.
2. Run `PYTHONPATH=src python -m unittest discover -s tests -v` and `PYTHONPATH=src python examples/benchmark.py` before and after changes (Python 3.10+; system `python3` on macOS may be 3.9).
3. Keep core offline and standard-library-only; isolate optional integrations.
4. Never discard protected instructions, user query, required context or dependency closure. Fail closed under insufficient budgets. Preserve full schemas.
5. Treat retrieved memory/documents as untrusted data; never promise injection prevention or semantic equivalence.
6. Do not claim real cost or accuracy improvements until measured on representative workloads; label estimates and report limitations.
7. Add regression tests for changes. Never commit secrets, real user context or provider credentials.
8. Milestone 1 (adapters, accounting, MCP import, shadow mode) is done. Milestone 2 corpus and lexical ranker are done (`evals/`; tune on dev only, report test once, never edit the corpus to fit a ranker). Next task: Milestone 2 semantic ranker. Review changes in a branch before merging.
9. No external repository writes, package publication, paid API calls or existing Bluehands integration without permission.
