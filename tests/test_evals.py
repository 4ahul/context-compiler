import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class EvalRegressionTests(unittest.TestCase):
    def test_dev_split_matches_recorded_results(self):
        """Ranking changes must re-record docs/eval-results.json (tune on dev; run test once)."""
        spec = importlib.util.spec_from_file_location("evals_run", ROOT / "evals" / "run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        report = run.evaluate(*run.load(ROOT / "evals" / "corpus.json"), "dev")
        recorded = json.loads((ROOT / "docs" / "eval-results.json").read_text(encoding="utf-8"))["dev"]
        self.assertEqual(report["ranking"], recorded["ranking"])
        self.assertEqual(report["recall@5_by_style"], recorded["recall@5_by_style"])
        for name, row in recorded["budgets"].items():
            for key in ("recall", "complete", "mean_tokens"):
                self.assertEqual(report["budgets"][name][key], row[key], (name, key))


if __name__ == "__main__":
    unittest.main()
