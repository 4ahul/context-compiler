"""Compile a JSON manifest locally."""
import argparse
from dataclasses import asdict
import json
import sys
from .compiler import Compiler, ContextItem, InvalidContext, BudgetExceeded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="JSON file containing compile arguments")
    args = parser.parse_args()
    try:
        with open(args.manifest, encoding="utf-8") as file:
            data = json.load(file)
        data["items"] = [ContextItem(**item) for item in data.get("items", [])]
        result = Compiler().compile(**data)
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Compilation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
