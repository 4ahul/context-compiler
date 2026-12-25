"""Compile a JSON manifest locally."""
import argparse
from dataclasses import asdict
import json
import sys
from .compiler import Compiler, ContextItem
from .providers import AnthropicMessages, OpenAIChat, OpenAIResponses

ADAPTERS = {a.name: a for a in (OpenAIChat, OpenAIResponses, AnthropicMessages)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="JSON file containing compile arguments")
    parser.add_argument("--provider", choices=sorted(ADAPTERS),
                        help="budget and emit the provider request body (no network calls)")
    args = parser.parse_args()
    try:
        with open(args.manifest, encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
            raise ValueError("manifest must be a JSON object with an items list")
        data["items"] = [ContextItem(**item) for item in data.get("items", [])]
        adapter = ADAPTERS[args.provider]() if args.provider else None
        result = Compiler(adapter=adapter).compile(**data)
        output = asdict(result)
        if adapter:
            output["provider_body"] = adapter.format(result.messages, result.tools)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        print(f"Compilation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
