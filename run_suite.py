"""
Entry point. Two run modes:

  python run_suite.py --suite suites/sample_suite.json --mode pointwise
  python run_suite.py --suite suites/sample_suite.json --mode pairwise

Pointwise mode scores `model_output_a` standalone (point this at whichever
config's outputs you want an absolute quality read on).
Pairwise mode compares `model_output_a` vs `model_output_b` head-to-head,
in both presentation orders, and declares a winner -- this is the A/B
comparison the assignment requires (prompt v1 vs v2 here, by default).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from judge.aggregate import aggregate_pairwise, aggregate_pointwise
from judge.pairwise import score_pair
from judge.pointwise import score_case


def run_pointwise(suite: dict) -> dict:
    results = []
    for case in suite["cases"]:
        tc = {**case, "model_output": case["model_output_a"]}
        results.append(score_case(tc))
    return aggregate_pointwise(results)


def run_pairwise(suite: dict) -> dict:
    results = []
    for case in suite["cases"]:
        results.append(score_pair(case, case["model_output_a"], case["model_output_b"]))
    report = aggregate_pairwise(results)
    report["config_a_name"] = suite.get("config_a_name", "A")
    report["config_b_name"] = suite.get("config_b_name", "B")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="suites/sample_suite.json")
    parser.add_argument("--mode", choices=["pointwise", "pairwise"], default="pairwise")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text())
    report = run_pointwise(suite) if args.mode == "pointwise" else run_pairwise(suite)

    out_path = args.out or f"reports/{args.mode}_report.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))

    summary = {k: v for k, v in report.items() if k != "per_case"}
    print(json.dumps(summary, indent=2))
    print(f"\nFull report written to {out_path}")
