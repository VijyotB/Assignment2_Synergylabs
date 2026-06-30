"""
Pairwise A-vs-B scoring. Fits best when comparing two configs directly
(prompt v1 vs v2, model A vs B) and you care about relative preference
more than an absolute score.

Position-bias mitigation: every pair is judged in BOTH orders (A-first
and B-first). If the verdict flips between orders, that case is recorded
as a flip and excluded from a confident winner call (counted as a tie
unless one side wins in both orders). The flip rate across the suite is
reported directly -- this is the measurement the assignment asks for,
not just a mitigation we claim to apply.
"""
from __future__ import annotations

from judge.client import call_judge
from judge.rubric import PAIRWISE_SYSTEM


def _judge_pair(test_case: dict, first_label: str, first_text: str, second_label: str, second_text: str) -> dict:
    user_prompt = (
        f"INSTRUCTION / SYSTEM PROMPT GIVEN TO BOTH MODELS:\n{test_case.get('system_prompt', '(none)')}\n\n"
        f"INPUT:\n{test_case['input']}\n\n"
        f"RESPONSE A:\n{first_text}\n\n"
        f"RESPONSE B:\n{second_text}\n\n"
        f"EXPECTED OUTPUT (reference, optional): {test_case.get('expected_output', '(none provided)')}"
    )
    return call_judge(PAIRWISE_SYSTEM, user_prompt)


def score_pair(test_case: dict, output_a: str, output_b: str) -> dict:
    """Runs the judge in both presentation orders and reports flip status."""
    run1 = _judge_pair(test_case, "A", output_a, "B", output_b)  # A shown first
    run2 = _judge_pair(test_case, "B", output_b, "A", output_a)  # B shown first

    winner1 = run1["parsed"].get("winner") if run1["parsed"] else None
    winner2 = run2["parsed"].get("winner") if run2["parsed"] else None

    # Translate the position winner ("A", "B", "tie") to config winner ("A", "B", "tie")
    # In run1: position A is config A, position B is config B.
    config_winner1 = winner1 if winner1 in ("A", "B", "tie") else "tie"
    # In run2: position A is config B, position B is config A.
    config_winner2 = "B" if winner2 == "A" else "A" if winner2 == "B" else "tie"

    flipped = (config_winner1 != "tie" and config_winner2 != "tie" and config_winner1 != config_winner2)

    if config_winner1 == config_winner2 and config_winner1 != "tie":
        final_winner = config_winner1
    else:
        final_winner = "tie"  # disagreement across order -> don't trust a confident winner

    total_tokens = (
        run1["usage"].get("input_tokens", 0) + run1["usage"].get("output_tokens", 0)
        + run2["usage"].get("input_tokens", 0) + run2["usage"].get("output_tokens", 0)
    )

    return {
        "case_id": test_case.get("id"),
        "order1_winner": winner1,
        "order2_winner": winner2,
        "flipped": flipped,
        "final_winner": final_winner,
        "parse_error": run1["parse_error"] or run2["parse_error"],
        "total_tokens": total_tokens,
    }


def flip_rate(pair_results: list[dict]) -> float:
    valid = [r for r in pair_results if not r["parse_error"]]
    if not valid:
        return 0.0
    return sum(1 for r in valid if r["flipped"]) / len(valid)
