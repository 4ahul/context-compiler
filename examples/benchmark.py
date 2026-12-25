"""Synthetic, offline context selection benchmark. No model quality claims.

The shadow section uses a fake provider (word-count tokenizer plus fixed
overhead), so its "actual" numbers only exercise the reconciliation path.
"""
from contextcompiler import AnthropicMessages, Compiler, ContextItem, OpenAIChat, OpenAIResponses, shadow
from contextcompiler.compiler import WORD, serialize
import json
import time


def fake_provider(adapter, request):
    tokens = len(WORD.findall(serialize(request))) + 7
    if isinstance(adapter, AnthropicMessages):
        return {"usage": {"input_tokens": tokens, "output_tokens": 0}}
    if isinstance(adapter, OpenAIResponses):
        return {"usage": {"input_tokens": tokens, "output_tokens": 0}}
    return {"usage": {"prompt_tokens": tokens, "completion_tokens": 0}}


def main():
    items = [
        ContextItem("billing-policy", "instruction", "Validate available credits before charging."),
        ContextItem("pricing", "document", "Credits are reserved before an application build.", tags=("credits",), required=True),
        ContextItem("validate-credits", "tool", {
            "type": "function", "function": {
                "name": "validate_credits", "description": "Validate credits before building",
                "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]},
            },
        }, depends_on=("billing-policy",)),
    ]
    for i in range(100):
        items.append(ContextItem(f"calendar-{i}", "tool", {
            "type": "function", "function": {
                "name": f"calendar_{i}", "description": f"Calendar events and meeting schedules. {'Scheduling details. ' * 12}",
                "parameters": {"type": "object", "properties": {"calendar_id": {"type": "string"}}},
            },
        }))
    for i in range(50):
        items.append(ContextItem(f"travel-{i}", "document", "Travel itineraries, hotels, flights. " * 28))
    task = dict(system_prompt="Never charge without authorization.",
                query="Validate credits before building an application.",
                items=items, token_budget=1000)
    expected = {"billing-policy", "pricing", "validate-credits"}
    start = time.perf_counter()
    result = Compiler().compile(**task)
    elapsed = (time.perf_counter() - start) * 1000
    assert {d.id for d in result.decisions if d.included} == expected

    # Large catalog: 800 relevant tools/documents, roomy budget (most candidates fit).
    catalog = [ContextItem("policy", "instruction", "Validate credits before charging.")]
    for i in range(800):
        if i % 2:
            catalog.append(ContextItem(f"tool-{i}", "tool", {"type": "function", "function": {
                "name": f"credits_{i}", "description": "Credits tool " + "detail " * 20,
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}}))
        else:
            catalog.append(ContextItem(f"doc-{i}", "document", "Credits evidence " * 30))
    start = time.perf_counter()
    large = Compiler().compile(system_prompt="s", query="validate credits", items=catalog, token_budget=320000)
    large_ms = (time.perf_counter() - start) * 1000

    shadows = {}
    for adapter in (OpenAIChat(), OpenAIResponses(), AnthropicMessages()):
        run = shadow(Compiler(adapter=adapter), **task)
        assert {d.id for d in run.compiled.decisions if d.included} == expected
        # Shadow mode sends the original request; the compiled one is only reported.
        sent = adapter.request(run.original, model="fake-model", max_output_tokens=1024)
        report = run.report(adapter.usage(fake_provider(adapter, sent)))
        report.pop("excluded_ids")
        shadows[adapter.name] = report
    print(json.dumps({
        "workload": "synthetic billing task; 153 candidate items",
        "counter": result.counter_name,
        "original_estimated_tokens": result.original_tokens,
        "selected_estimated_tokens": result.selected_tokens,
        "estimated_reduction_pct": round(result.reduction * 100, 2),
        "required_and_expected_items_retained": True,
        "compiler_latency_ms": round(elapsed, 3),
        "model_quality_measured": False,
        "large_catalog": {"candidate_items": len(catalog), "selected_items": sum(d.included for d in large.decisions),
                          "compiler_latency_ms": round(large_ms, 3)},
        "shadow_fake_provider": shadows,
    }, indent=2))


if __name__ == "__main__":
    main()
