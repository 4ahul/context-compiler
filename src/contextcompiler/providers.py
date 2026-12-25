"""Provider adapters, usage reconciliation, MCP import and shadow mode.

Offline only: adapters build plain request dicts and parse plain response
dicts. They never call a provider, execute a tool or import a provider SDK.
SDK response objects can be converted first (e.g. ``response.model_dump()``).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import sys
from typing import Any, Protocol

from .compiler import BudgetExceeded, Compilation, Compiler, ContextItem, InvalidContext


@dataclass(frozen=True)
class Usage:
    """Provider-reported tokens, split by billing category."""
    input_tokens: int  # uncached input, billed at the base rate
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


class Adapter(Protocol):
    """Contract every provider adapter satisfies (see tests/test_providers.py)."""
    name: str

    def format(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """Provider-native body without model/output settings. The compiler counts this."""

    def request(self, compilation: Compilation, *, model: str, max_output_tokens: int,
                **extra: Any) -> dict[str, Any]:
        """Complete request body for the provider API."""

    def usage(self, response: dict[str, Any]) -> Usage:
        """Parse provider-reported usage from a response dict."""


def _tool_parts(tool: dict[str, Any]) -> tuple[str, Any, dict[str, Any] | None, Any]:
    """Name, description, JSON schema and strict flag from OpenAI, Anthropic or MCP shapes."""
    fn = tool["function"] if tool.get("type") == "function" and isinstance(tool.get("function"), dict) else tool
    schema = next((fn[k] for k in ("parameters", "input_schema", "inputSchema") if k in fn), None)
    name = fn.get("name")
    if not isinstance(name, str) or not name or (schema is not None and not isinstance(schema, dict)):
        raise InvalidContext(f"Unrecognized tool definition: {name!r}")
    return name, fn.get("description"), schema, fn.get("strict")


def _unique_names(tools: list[dict[str, Any]]) -> None:
    names = [t.get("name") or (t["function"].get("name") if isinstance(t.get("function"), dict) else None)
             for t in tools]
    if any(n is not None and not isinstance(n, str) for n in names):
        raise InvalidContext("Tool names must be strings")
    dupes = sorted({n for n in names if n and names.count(n) > 1})
    if dupes:
        raise InvalidContext(f"Duplicate tool names for provider: {dupes}")


def _usage(response: dict[str, Any]) -> dict[str, Any]:
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        raise InvalidContext("Response has no usage dict (streaming responses must request usage)")
    return usage


def _openai_usage(u: dict[str, Any], input_key: str, output_key: str) -> Usage:
    total = _count(u, input_key, True)  # OpenAI input counts include cached tokens
    details = u.get(input_key + "_details") or {}
    if not isinstance(details, dict):
        raise InvalidContext(f"Invalid usage field {input_key}_details")
    cached = _count(details, "cached_tokens")
    if cached > total:
        raise InvalidContext(f"cached_tokens exceeds {input_key}")
    return Usage(total - cached, _count(u, output_key, True), cache_read_tokens=cached)


def _count(usage: dict[str, Any], key: str, required: bool = False) -> int:
    if required and usage.get(key) is None:
        raise InvalidContext(f"Missing usage field {key}")
    value = usage.get(key) or 0
    if type(value) is not int or value < 0:
        raise InvalidContext(f"Invalid usage field {key}: {value!r}")
    return value


class _Base:
    name = "base"
    max_tokens_key = "max_tokens"

    def request(self, compilation: Compilation, *, model: str, max_output_tokens: int,
                **extra: Any) -> dict[str, Any]:
        if compilation.provider != self.name:
            raise InvalidContext(f"Compiled for {compilation.provider!r}; recompile with "
                                 f"Compiler(adapter=...) for {self.name!r} so the budget holds")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise InvalidContext("max_output_tokens must be a positive integer")
        reserved = {"messages", "input", "system", "tools", "model", self.max_tokens_key} & extra.keys()
        if reserved:  # compiled content and budgeted settings come only from the compilation
            raise InvalidContext(f"Settings may not override compiled content: {sorted(reserved)}")
        body = self.format(deepcopy(compilation.messages), deepcopy(compilation.tools))
        return {**extra, "model": model, self.max_tokens_key: max_output_tokens, **body}


class OpenAIChat(_Base):
    """OpenAI Chat Completions: ``POST /v1/chat/completions``."""
    name = "openai-chat"
    max_tokens_key = "max_completion_tokens"

    def format(self, messages, tools):
        out = []
        for tool in tools:
            if "type" in tool and (tool["type"] != "function" or isinstance(tool.get("function"), dict)):
                out.append(tool)  # already native (nested function or other typed tool)
                continue
            name, description, schema, strict = _tool_parts(tool)
            fn = {"name": name}
            if description is not None:
                fn["description"] = description
            if schema is not None:
                fn["parameters"] = schema
            if strict is not None:
                fn["strict"] = strict
            out.append({"type": "function", "function": fn})
        _unique_names(out)
        body = {"messages": messages}
        if out:  # the API rejects an empty tools array
            body["tools"] = out
        return body

    def usage(self, response):
        return _openai_usage(_usage(response), "prompt_tokens", "completion_tokens")


class OpenAIResponses(_Base):
    """OpenAI Responses API: ``POST /v1/responses``."""
    name = "openai-responses"
    max_tokens_key = "max_output_tokens"

    def format(self, messages, tools):
        out = []
        for tool in tools:
            if "type" in tool and not isinstance(tool.get("function"), dict):
                out.append(tool)  # already native (flat function or built-in tool)
                continue
            name, description, schema, strict = _tool_parts(tool)
            t = {"type": "function", "name": name}
            if description is not None:
                t["description"] = description
            t["parameters"] = schema if schema is not None else {"type": "object", "properties": {}}
            t["strict"] = bool(strict)  # explicit: never inherit a provider default
            out.append(t)
        _unique_names(out)
        body = {"input": messages}
        if out:
            body["tools"] = out
        return body

    def usage(self, response):
        return _openai_usage(_usage(response), "input_tokens", "output_tokens")


class AnthropicMessages(_Base):
    """Anthropic Messages API: ``POST /v1/messages``."""
    name = "anthropic-messages"

    def format(self, messages, tools):
        out = []
        for tool in tools:
            if "input_schema" in tool or tool.get("type") not in (None, "function", "custom"):
                out.append(tool)  # native custom or server tool
                continue
            name, description, schema, strict = _tool_parts(tool)
            t = {"name": name}
            if description is not None:
                t["description"] = description
            t["input_schema"] = schema if schema is not None else {"type": "object", "properties": {}}
            if strict is not None:
                t["strict"] = strict
            out.append(t)
        _unique_names(out)
        # Each instruction stays its own system block; data and query stay user-role.
        body = {
            "system": [{"type": "text", "text": m["content"]} for m in messages if m["role"] == "system"],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": m["content"]} for m in messages if m["role"] == "user"]}],
        }
        if out:
            body["tools"] = out
        return body

    def usage(self, response):
        u = _usage(response)
        return Usage(_count(u, "input_tokens", True), _count(u, "output_tokens", True),
                     cache_read_tokens=_count(u, "cache_read_input_tokens"),
                     cache_write_tokens=_count(u, "cache_creation_input_tokens"))


def reconcile(compilation: Compilation, usage: Usage, *,
              max_output_tokens: int | None = None) -> dict[str, Any]:
    """Compare the compiler's estimate with provider-reported usage for the same request.

    ``estimate_ratio`` (actual / estimated) can calibrate budgets; it includes
    provider framing overhead that local counters cannot see.
    """
    est, actual = compilation.selected_tokens, usage.total_input_tokens
    return {
        "provider": compilation.provider,
        "counter": compilation.counter_name,
        "estimated_input_tokens": est,
        "actual_input_tokens": actual,
        "estimate_error_tokens": est - actual,  # positive = overestimate
        "estimate_ratio": round(actual / est, 4) if est else None,
        "estimated_tool_tokens": compilation.tool_tokens,
        "uncached_input_tokens": usage.input_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "output_tokens": usage.output_tokens,
        "output_reserved": max_output_tokens,
        "output_within_reserve": None if max_output_tokens is None else usage.output_tokens <= max_output_tokens,
    }


def from_mcp_tools(tools: list[dict[str, Any]] | dict[str, Any], *, server: str | None = None,
                   required: tuple[str, ...] | list[str] = ()) -> list[ContextItem]:
    """Turn MCP ``tools/list`` metadata into tool items. Never executes tools.

    The full MCP tool dict (inputSchema, annotations, ...) is kept as item
    content. Item ID is ``server/name`` when ``server`` is given, else ``name``;
    the provider-facing tool name is always the unchanged MCP name.
    """
    if isinstance(tools, dict):
        tools = tools.get("tools")
    if not isinstance(tools, list):
        raise InvalidContext("Expected an MCP tools list or tools/list result")
    items = []
    for tool in tools:
        if (not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]
                or not isinstance(tool.get("inputSchema"), dict)):
            raise InvalidContext(f"Invalid MCP tool: {str(tool)[:80]}")
        item_id = f"{server}/{tool['name']}" if server else tool["name"]
        items.append(ContextItem(item_id, "tool", deepcopy(tool), required=tool["name"] in required))
    unknown = set(required) - {t["name"] for t in tools}
    if unknown:
        raise InvalidContext(f"Required MCP tools not found: {sorted(unknown)}")
    return items


@dataclass(frozen=True)
class Shadow:
    """Shadow-mode result: send ``original``; ``compiled`` is what would have been sent."""
    original: Compilation
    compiled: Compilation | None
    error: str | None = None

    def report(self, usage: Usage | None = None) -> dict[str, Any]:
        c = self.compiled
        out = {
            "provider": self.original.provider,
            "original_estimated_tokens": self.original.selected_tokens,
            "compiled_estimated_tokens": c.selected_tokens if c else None,
            "estimated_reduction_pct": round(c.reduction * 100, 2) if c else None,
            "excluded_ids": [d.id for d in c.decisions if not d.included] if c else [],
            "error": self.error,
        }
        if usage is not None:
            ratio = reconcile(self.original, usage)["estimate_ratio"]
            out["original_actual_input_tokens"] = usage.total_input_tokens
            out["calibration_ratio"] = ratio
            # Extrapolation from the original's ratio; not a measured value.
            out["projected_compiled_input_tokens"] = round(c.selected_tokens * ratio) if c and ratio else None
        return out


def shadow(compiler: Compiler, *, system_prompt: str, query: str,
           items: list[ContextItem] | tuple[ContextItem, ...] = (), token_budget: int) -> Shadow:
    """Compile for reporting only; the returned ``original`` keeps every item.

    Invalid manifests still raise. A budget failure is recorded, not raised,
    so shadow mode never blocks the original request.
    """
    original = compiler.compile(system_prompt=system_prompt, query=query, token_budget=sys.maxsize,
                                items=[replace(i, required=True) if isinstance(i, ContextItem) else i
                                       for i in items])
    try:
        compiled = compiler.compile(system_prompt=system_prompt, query=query, items=items,
                                    token_budget=token_budget)
    except BudgetExceeded as exc:
        return Shadow(original, None, str(exc))
    return Shadow(original, compiled)
