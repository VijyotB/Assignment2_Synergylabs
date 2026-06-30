"""
Pointwise scoring: judge rates a single (input, output) pair against the
rubric, independent of any other output. Fits best when you want an
absolute quality bar per case (pass/fail gating, regression tracking over
time) rather than a head-to-head preference.
"""
from __future__ import annotations

from judge.client import call_judge
from judge.rubric import POINTWISE_SYSTEM


def score_case(test_case: dict) -> dict:
    user_prompt = (
        f"INSTRUCTION / SYSTEM PROMPT GIVEN TO THE MODEL:\n{test_case.get('system_prompt', '(none)')}\n\n"
        f"INPUT:\n{test_case['input']}\n\n"
        f"MODEL OUTPUT TO JUDGE:\n{test_case['model_output']}\n\n"
        f"EXPECTED OUTPUT (if provided, use as a reference, not a literal match requirement):\n"
        f"{test_case.get('expected_output', '(none provided)')}\n\n"
        f"ADDITIONAL CRITERIA NOTES: {test_case.get('criteria', '(none)')}"
    )
    result = call_judge(POINTWISE_SYSTEM, user_prompt)
    return {
        "case_id": test_case.get("id"),
        "parsed": result["parsed"],
        "parse_error": result["parse_error"],
        "usage": result["usage"],
    }
