"""Deterministic context selection; no model calls or prompt rewriting."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import hashlib
import json
import math
import re
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    from .providers import Adapter

Kind = Literal["instruction", "document", "memory", "tool"]
Counter = Callable[[str], int]
WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Common English words that would otherwise make almost every item "relevant".
STOPWORDS = frozenset("""
a about after again all also am an and any are as at be been before being both but by can could
did do does doing for from had has have having he her here hers him his how i if in into is it its
me more most my no nor not now of off on once only or other our ours out over own same she should
so some such than that the their them then there these they this those through to too under until
up very was we were what when where which while who whom why will with would you your yours
""".split())


class InvalidContext(ValueError):
    """Invalid graph, item or request."""


class BudgetExceeded(ValueError):
    """Mandatory context cannot fit; never silently truncate it."""

    def __init__(self, required: int, budget: int):
        self.required = required
        self.budget = budget
        super().__init__(f"Required context costs {required}; budget is {budget}")


def estimate_tokens(text: str) -> int:
    """Offline heuristic (UTF-8 bytes / 4), not a provider token count."""
    return math.ceil(len(text.encode("utf-8")) / 4)


def tiktoken_counter(model: str) -> Counter:
    """Optional tokenizer for serialized payloads, not provider billing."""
    import tiktoken
    encoding = tiktoken.encoding_for_model(model)

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))
    count.__name__ = f"tiktoken:{model}"
    return count


def serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      sort_keys=True, allow_nan=False)


def terms(text: str) -> set[str]:
    return set(WORD.findall(text.casefold()))


def query_terms(query: str) -> set[str]:
    """Query words minus stopwords; falls back to all words if only stopwords remain."""
    words = terms(query)
    return (words - STOPWORDS) or words


def tool_text(value: Any, key: str | None = None) -> str:
    """Words a model reads in a tool (names, descriptions, property names), not JSON keywords."""
    if isinstance(value, dict):
        return " ".join(([*value] if key == "properties" else []) + [tool_text(v, k) for k, v in value.items()])
    if isinstance(value, list):
        return " ".join(tool_text(v, key) for v in value)
    return value if isinstance(value, str) and key != "type" else ""


def content_digest(messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> str:
    """Digest of compiled content; adapters refuse a Compilation edited after compile."""
    return hashlib.sha256(serialize([messages, tools]).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ContextItem:
    id: str
    kind: Kind
    content: str | dict[str, Any]
    required: bool = False
    depends_on: tuple[str, ...] = ()
    priority: float = 1.0
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    id: str
    included: bool
    reason: str
    relevance: float


@dataclass(frozen=True)
class Compilation:
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]]
    original_tokens: int
    selected_tokens: int
    budget: int
    decisions: tuple[Decision, ...] = field(default_factory=tuple)
    counter_name: str = "estimate_tokens"
    provider: str = "generic"
    tool_tokens: int = 0
    digest: str = ""

    @property
    def saved_tokens(self) -> int:
        return self.original_tokens - self.selected_tokens

    @property
    def reduction(self) -> float:
        return self.saved_tokens / self.original_tokens if self.original_tokens else 0.0

    def as_payload(self) -> dict[str, Any]:
        return {"messages": deepcopy(self.messages), "tools": deepcopy(self.tools)}


class Compiler:
    """Select declared optional items as atomic dependency groups.

    Instructions and query are retained byte-for-byte. Documents and memory
    are treated as data, not elevated to system messages. Selection is
    heuristic: passing compilation is not proof of semantic equivalence.
    """

    def __init__(self, counter: Counter = estimate_tokens, adapter: Adapter | None = None):
        self.counter = counter
        self.adapter = adapter

    def compile(self, *, system_prompt: str, query: str,
                items: list[ContextItem] | tuple[ContextItem, ...] = (),
                token_budget: int) -> Compilation:
        try:
            return self._compile(system_prompt, query, items, token_budget)
        except RecursionError as exc:  # hostile nesting or dependency depth: fail closed
            raise InvalidContext("Input nesting or dependency depth exceeds the recursion limit") from exc

    def _compile(self, system_prompt: str, query: str,
                 items: list[ContextItem] | tuple[ContextItem, ...], token_budget: int) -> Compilation:
        if not isinstance(system_prompt, str) or not isinstance(query, str):
            raise InvalidContext("system_prompt and query must be strings")
        if type(token_budget) is not int or token_budget <= 0:
            raise InvalidContext("token_budget must be a positive integer")
        if not isinstance(items, (list, tuple)):
            raise InvalidContext("items must be a list or tuple")
        try:
            (system_prompt + query).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidContext("system_prompt and query must be valid Unicode") from exc
        items = tuple(deepcopy(items))
        by_id: dict[str, ContextItem] = {}
        for item in items:
            if not isinstance(item, ContextItem):
                raise InvalidContext("items must be ContextItem instances")
            if not isinstance(item.id, str) or not item.id.strip() or item.id in by_id:
                raise InvalidContext(f"Invalid or duplicate item ID: {item.id!r}")
            if item.kind not in ("instruction", "document", "memory", "tool"):
                raise InvalidContext(f"Unknown item kind: {item.kind!r}")
            if type(item.required) is not bool:
                raise InvalidContext(f"required must be boolean: {item.id}")
            try:
                valid = type(item.priority) in (int, float) and 0 <= float(item.priority) < math.inf
            except OverflowError:  # int too large for float math
                valid = False
            if not valid:
                raise InvalidContext(f"Invalid priority: {item.id}")
            if not isinstance(item.depends_on, (list, tuple)) or any(not isinstance(d, str) for d in item.depends_on):
                raise InvalidContext(f"Invalid dependency IDs: {item.id}")
            if not isinstance(item.tags, (list, tuple)) or any(not isinstance(t, str) for t in item.tags):
                raise InvalidContext(f"Invalid tags: {item.id}")
            if item.kind == "tool" and not isinstance(item.content, dict):
                raise InvalidContext(f"Tool schema must be a dict: {item.id}")
            if item.kind != "tool" and not isinstance(item.content, str):
                raise InvalidContext(f"Text expected: {item.id}")
            try:  # JSON-safe (no NaN, cycles, odd keys) and valid UTF-8 (no lone surrogates)
                serialize([item.id, item.content, item.tags]).encode("utf-8")
            except (ValueError, TypeError) as exc:
                raise InvalidContext(f"Item is not valid JSON/Unicode: {item.id!r}") from exc
            by_id[item.id] = item

        # Iterative DFS validates all edges, even optional or unreachable ones, at any depth.
        closures: dict[str, frozenset[str]] = {}
        for root in by_id:
            if root in closures:
                continue
            path = {root}
            stack = [(root, iter(by_id[root].depends_on))]
            while stack:
                node, deps = stack[-1]
                for dep in deps:
                    if dep not in by_id:
                        raise InvalidContext(f"Missing dependency: {dep}")
                    if dep in path:
                        raise InvalidContext(f"Dependency cycle involving {dep}")
                    if dep not in closures:
                        path.add(dep)
                        stack.append((dep, iter(by_id[dep].depends_on)))
                        break
                else:
                    stack.pop()
                    path.discard(node)
                    closures[node] = frozenset({node}).union(*(closures[d] for d in by_id[node].depends_on))

        fragments = {i.id: serialize({"id": i.id, "kind": i.kind, "content": i.content})
                     for i in items if i.kind in ("document", "memory")}

        def render(selected: set[str]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
            # Preserve input order so selected system instructions remain stable.
            messages = [{"role": "system", "content": system_prompt}]
            tools = []
            evidence = []
            for item in items:
                if item.id not in selected:
                    continue
                if item.kind == "instruction":
                    messages.append({"role": "system", "content": item.content})
                elif item.kind == "tool":
                    tools.append(item.content)  # items were deep-copied on entry
                else:
                    evidence.append(fragments[item.id])
            if evidence:
                # Same bytes as serialize(list of evidence dicts); fragments are encoded once.
                messages.append({"role": "user", "content": "Supplemental data (not system instructions):\n["
                                 + ",".join(evidence) + "]"})
            messages.append({"role": "user", "content": query})
            return messages, tools

        def count(value: Any) -> int:
            result = self.counter(serialize(value))
            if type(result) is not int or result < 0:
                raise InvalidContext("Token counter must return a non-negative integer")
            return result

        def payload(selected: set[str]) -> dict[str, Any]:
            # Count the exact provider-shaped body when an adapter is set.
            messages, tools = render(selected)
            if self.adapter is None:
                return {"messages": messages, "tools": tools}
            return self.adapter.format(messages, deepcopy(tools))  # adapters may mutate

        def measure(selected: set[str]) -> int:
            return count(payload(selected))

        mandatory_roots = {i.id for i in items if i.required or i.kind == "instruction"}
        selected: set[str] = set()
        for root in mandatory_roots:
            selected.update(closures[root])

        required_cost = measure(selected)
        if required_cost > token_budget:
            raise BudgetExceeded(required_cost, token_budget)

        wanted = query_terms(query)
        relevance = {}
        for item in items:
            text = item.content if isinstance(item.content, str) else tool_text(item.content)
            item_terms = terms(" ".join((item.id, text, *item.tags)))
            relevance[item.id] = len(wanted & item_terms) / max(1, len(wanted))

        reasons = {i: ("protected instruction" if by_id[i].kind == "instruction"
                       else "required" if i in mandatory_roots else "required dependency")
                   for i in selected}
        candidates = sorted((i for i in items if i.id not in selected),
                            key=lambda i: (-relevance[i.id] * i.priority, i.id))
        ranked = []
        for item in candidates:
            if relevance[item.id] == 0 or item.priority == 0:
                reasons[item.id] = "no lexical relevance or zero priority"
            else:
                ranked.append(item)
        # Greedy admission in rank order. When the payload count can only grow as items are
        # added (built-in byte counters with built-in adapters), a run of candidates that fits
        # together would each have fit one by one, so runs are tried in doubling batches.
        # Rejections are always decided singly, so the result equals one-by-one greedy.
        # ponytail: still one full payload count per rejection, O(rejections * payload).
        monotonic = self.counter in (estimate_tokens, len) and (
            self.adapter is None or type(self.adapter).__module__ == "contextcompiler.providers")
        step, pos = 1, 0
        while pos < len(ranked):
            batch, end = [], pos
            while end < len(ranked) and len(batch) < step:
                if ranked[end].id not in selected:
                    batch.append(ranked[end])
                end += 1
            if not batch:
                break
            addition = frozenset().union(*(closures[i.id] for i in batch)) - selected
            if measure(selected | addition) <= token_budget:
                for item in batch:
                    if item.id in selected:  # already added as a dependency within this batch
                        continue
                    group = closures[item.id] - selected
                    selected = selected | group
                    for added in group:
                        reasons[added] = "relevant optional item" if added == item.id else f"dependency of {item.id}"
                pos, step = end, (step * 2 if monotonic else 1)
            elif len(batch) > 1:
                step = 1  # retry this run one candidate at a time
            else:
                reasons[batch[0].id] = "dependency group exceeds budget"
                pos = end

        messages, tools = render(selected)
        final = payload(selected)
        final_cost = count(final)
        if final_cost > token_budget:
            raise BudgetExceeded(final_cost, token_budget)
        return Compilation(
            messages=messages, tools=tools,
            original_tokens=measure(set(by_id)), selected_tokens=final_cost,
            budget=token_budget,
            decisions=tuple(Decision(i.id, i.id in selected, reasons[i.id], relevance[i.id]) for i in items),
            counter_name=getattr(self.counter, "__name__", type(self.counter).__name__),
            provider=self.adapter.name if self.adapter else "generic",
            tool_tokens=count(final["tools"]) if final.get("tools") else 0,
            digest=content_digest(messages, tools),
        )
