"""Selection-quality evaluation on the synthetic corpus in evals/corpus.json.

Offline, no model calls. Tasks split deterministically into dev/test by task-id
hash: tune ranking changes on dev only, report test. Measures ranking quality
(recall@k, all-needed-in-top-k, MRR) and end-to-end recall at several token
budgets versus static full context. Synthetic data: not proof of real-world
accuracy or cost.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import pathlib
import statistics
import time

from contextcompiler import Compiler, ContextItem, from_mcp_tools

SYSTEM = "You are an operations assistant. Use tools only when they are needed."
KS = (1, 3, 5, 10)
BUDGET_FRACTIONS = (0.05, 0.10, 0.25)


def split_of(task_id: str) -> str:
    return "test" if hashlib.sha256(task_id.encode()).digest()[0] % 2 else "dev"


def load(path: pathlib.Path):
    corpus = json.loads(path.read_text(encoding="utf-8"))
    items = from_mcp_tools(corpus["tools"]) + [
        ContextItem(d["id"], "document", d["text"]) for d in corpus["documents"]]
    return corpus, items


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def evaluate(corpus, items, split: str) -> dict:
    tasks = [t for t in corpus["tasks"] if split == "all" or split_of(t["id"]) == split]
    full = Compiler().compile(system_prompt=SYSTEM, query="", token_budget=10**9,
                              items=[replace(i, required=True) for i in items]).selected_tokens
    budgets = [max(200, round(full * f)) for f in BUDGET_FRACTIONS]
    rows = []
    for task in tasks:
        expected = set(task["expected_tools"]) | set(task["expected_documents"])
        row = {"style": task["style"]}
        for b, budget in enumerate(budgets):
            start = time.perf_counter()
            result = Compiler().compile(system_prompt=SYSTEM, query=task["query"], items=items, token_budget=budget)
            row[f"ms@b{b}"] = (time.perf_counter() - start) * 1000
            included = {d.id for d in result.decisions if d.included}
            row[f"recall@b{b}"] = len(expected & included) / len(expected)
            row[f"complete@b{b}"] = float(expected <= included)
            row[f"tokens@b{b}"] = result.selected_tokens
            row["full_tokens"] = result.original_tokens
        ranked = [d.id for d in sorted(result.decisions, key=lambda d: (-d.relevance, d.id)) if d.relevance > 0]
        for k in KS:
            row[f"recall@{k}"] = len(expected & set(ranked[:k])) / len(expected)
            row[f"complete@{k}"] = float(expected <= set(ranked[:k]))
        first = next((n for n, i in enumerate(ranked, 1) if i in expected), None)
        row["mrr"] = 1 / first if first else 0.0
        rows.append(row)

    def mean(key, subset=rows):
        return round(statistics.fmean(r[key] for r in subset), 4) if subset else None

    report = {
        "split": split, "tasks": len(rows), "candidate_items": len(items),
        "full_context_mean_tokens": round(statistics.fmean(r["full_tokens"] for r in rows)),
        "ranking": {**{f"recall@{k}": mean(f"recall@{k}") for k in KS},
                    **{f"complete@{k}": mean(f"complete@{k}") for k in KS}, "mrr": mean("mrr")},
        "budgets": {},
        "recall@5_by_style": {s: mean("recall@5", [r for r in rows if r["style"] == s])
                              for s in sorted({r["style"] for r in rows})},
    }
    for b, (budget, fraction) in enumerate(zip(budgets, BUDGET_FRACTIONS)):
        report["budgets"][f"{fraction:.0%} of full ({budget} tokens)"] = {
            "recall": mean(f"recall@b{b}"), "complete": mean(f"complete@b{b}"),
            "mean_tokens": round(statistics.fmean(r[f"tokens@b{b}"] for r in rows)),
            "p50_ms": round(pct([r[f"ms@b{b}"] for r in rows], 0.5), 2),
            "p95_ms": round(pct([r[f"ms@b{b}"] for r in rows], 0.95), 2),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--corpus", type=pathlib.Path, default=pathlib.Path(__file__).with_name("corpus.json"))
    args = parser.parse_args()
    corpus, items = load(args.corpus)
    print(json.dumps(evaluate(corpus, items, args.split), indent=2))


if __name__ == "__main__":
    main()
