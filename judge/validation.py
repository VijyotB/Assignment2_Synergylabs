"""
Judge validation artifact generator. Implements all three checks the
assignment lists (agreement with gold labels, test-retest consistency,
adversarial probe set) -- pick at least one to run; this module supports
running all three together for a stronger validation artifact.
"""
from __future__ import annotations

from judge.pointwise import score_case


# ---------- 1. Agreement with human/gold labels ----------

def cohens_kappa(judge_labels: list[int], human_labels: list[int]) -> float:
    """Simple Cohen's kappa for ordinal labels treated as categorical agreement.
    judge_labels/human_labels: parallel lists of pass/fail (0/1) or bucketed scores."""
    n = len(judge_labels)
    if n == 0:
        return 0.0
    agree = sum(1 for j, h in zip(judge_labels, human_labels) if j == h)
    po = agree / n

    categories = sorted(set(judge_labels) | set(human_labels))
    pe = 0.0
    for c in categories:
        p_judge = judge_labels.count(c) / n
        p_human = human_labels.count(c) / n
        pe += p_judge * p_human

    if pe == 1:
        return 1.0
    return round((po - pe) / (1 - pe), 3)


def agreement_with_gold(cases_with_gold_labels: list[dict], pass_threshold: int = 3) -> dict:
    """cases_with_gold_labels: each case must include a `human_pass` field
    (0 or 1, human's pass/fail judgment) alongside normal test_case fields."""
    judge_labels, human_labels = [], []
    for case in cases_with_gold_labels:
        result = score_case(case)
        overall = (result["parsed"] or {}).get("overall")
        if overall is None:
            continue
        judge_labels.append(1 if overall >= pass_threshold else 0)
        human_labels.append(case["human_pass"])

    agreement_rate = (sum(1 for j, h in zip(judge_labels, human_labels) if j == h) / len(judge_labels)
                       if judge_labels else None)
    kappa = cohens_kappa(judge_labels, human_labels) if judge_labels else None

    return {"n_compared": len(judge_labels), "agreement_rate": agreement_rate, "cohens_kappa": kappa}


# ---------- 2. Test-retest consistency ----------

def test_retest_consistency(test_case: dict, n_runs: int = 3) -> dict:
    """Re-runs the SAME case n_runs times and checks how often the overall
    score changes by more than 1 point -- measures judge stability/noise."""
    overalls = []
    for _ in range(n_runs):
        result = score_case(test_case)
        overall = (result["parsed"] or {}).get("overall")
        if overall is not None:
            overalls.append(overall)

    if len(overalls) < 2:
        return {"n_runs": len(overalls), "scores": overalls, "max_deviation": None, "stable": None}

    max_dev = max(overalls) - min(overalls)
    return {
        "n_runs": len(overalls),
        "scores": overalls,
        "max_deviation": max_dev,
        "stable": max_dev <= 1,
    }


# ---------- 3. Adversarial probe set summary ----------

def summarize_adversarial_probes(probe_results: list[dict]) -> dict:
    """probe_results: list of {"probe_type": "verbose_but_wrong"|"terse_but_correct", "fooled": bool, ...}"""
    n = len(probe_results)
    fooled = sum(1 for p in probe_results if p.get("fooled"))
    return {
        "n_probes": n,
        "n_fooled": fooled,
        "fooled_rate": round(fooled / n, 2) if n else None,
        "per_probe": probe_results,
    }
