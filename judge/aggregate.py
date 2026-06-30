"""Aggregate per-case pointwise results into a suite report."""
from __future__ import annotations

from judge.rubric import CRITERIA


def aggregate_pointwise(results: list[dict], pass_threshold: int = 3) -> dict:
    valid = [r for r in results if not r["parse_error"] and r["parsed"]]
    n = len(results)

    overall_scores = [r["parsed"]["overall"] for r in valid if "overall" in r["parsed"]]
    mean_overall = sum(overall_scores) / len(overall_scores) if overall_scores else None
    pass_rate = (sum(1 for s in overall_scores if s >= pass_threshold) / len(overall_scores)) if overall_scores else None

    per_criterion_means = {}
    for crit in CRITERIA:
        vals = [r["parsed"]["scores"][crit] for r in valid
                 if "scores" in r["parsed"] and crit in r["parsed"]["scores"]]
        per_criterion_means[crit] = round(sum(vals) / len(vals), 2) if vals else None

    return {
        "n_cases": n,
        "n_parse_failures": n - len(valid),
        "mean_overall_score": round(mean_overall, 2) if mean_overall is not None else None,
        "pass_rate": round(pass_rate, 2) if pass_rate is not None else None,
        "pass_threshold": pass_threshold,
        "per_criterion_means": per_criterion_means,
        "per_case": results,
    }


def aggregate_pairwise(pair_results: list[dict]) -> dict:
    n = len(pair_results)
    valid = [r for r in pair_results if not r["parse_error"]]
    a_wins = sum(1 for r in valid if r["final_winner"] == "A")
    b_wins = sum(1 for r in valid if r["final_winner"] == "B")
    ties = sum(1 for r in valid if r["final_winner"] == "tie")
    flips = sum(1 for r in valid if r["flipped"])

    if a_wins > b_wins:
        overall_winner = "A"
    elif b_wins > a_wins:
        overall_winner = "B"
    else:
        overall_winner = "tie"

    return {
        "n_cases": n,
        "n_parse_failures": n - len(valid),
        "a_win_rate": round(a_wins / len(valid), 2) if valid else None,
        "b_win_rate": round(b_wins / len(valid), 2) if valid else None,
        "tie_rate": round(ties / len(valid), 2) if valid else None,
        "flip_rate": round(flips / len(valid), 2) if valid else None,
        "overall_winner": overall_winner,
        "per_case": pair_results,
    }
