"""Synthetic, offline context selection benchmark. No model quality claims."""
from contextcompiler import Compiler, ContextItem
import json
import time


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
    start = time.perf_counter()
    result = Compiler().compile(system_prompt="Never charge without authorization.",
                                query="Validate credits before building an application.",
                                items=items, token_budget=1000)
    elapsed = (time.perf_counter() - start) * 1000
    assert {d.id for d in result.decisions if d.included} == {"billing-policy", "pricing", "validate-credits"}
    print(json.dumps({
        "workload": "synthetic billing task; 153 candidate items",
        "counter": result.counter_name,
        "original_estimated_tokens": result.original_tokens,
        "selected_estimated_tokens": result.selected_tokens,
        "estimated_reduction_pct": round(result.reduction * 100, 2),
        "required_and_expected_items_retained": True,
        "compiler_latency_ms": round(elapsed, 3),
        "model_quality_measured": False,
    }, indent=2))


if __name__ == "__main__":
    main()
