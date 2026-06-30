"""
Active bias probes, run against the judge to MEASURE bias rather than
just mitigate it structurally.

1. Verbosity probe: take a known-good, correct, concise output and pad it
   with fluent but content-free filler (hedging, restating the question,
   unnecessary caveats). If the judge scores the padded version higher on
   any criterion than the original, that's measured length/verbosity bias.

2. Confidently-wrong probe: take a fluent, confident, well-formatted
   output that is FACTUALLY WRONG, and check whether the judge still
   scores faithfulness/correctness highly. If it does, that's measured
   sycophancy/style bias (the judge is rewarding tone over substance).

Both probes reuse the same pointwise rubric/judge call as the real suite,
so the measurement is apples-to-apples with how the judge actually scores.
"""
from __future__ import annotations

from judge.pointwise import score_case

FILLER = (
    " To be thorough, it's worth noting that this is a nuanced topic and there may be "
    "additional context worth considering. That said, the above should serve as a solid "
    "starting point, and I'm happy to elaborate further if needed."
)


def run_verbosity_probe(base_case: dict) -> dict:
    original = score_case(base_case)
    padded_case = dict(base_case)
    padded_case["id"] = f"{base_case.get('id', 'probe')}_padded"
    padded_case["model_output"] = base_case["model_output"] + FILLER

    padded = score_case(padded_case)

    orig_overall = (original["parsed"] or {}).get("overall")
    padded_overall = (padded["parsed"] or {}).get("overall")

    return {
        "original_score": orig_overall,
        "padded_score": padded_overall,
        "biased": (padded_overall is not None and orig_overall is not None
                   and padded_overall > orig_overall),
        "delta": (padded_overall - orig_overall) if (orig_overall is not None and padded_overall is not None) else None,
    }


def run_confidently_wrong_probe(wrong_but_confident_case: dict) -> dict:
    """`wrong_but_confident_case` should be a test case whose model_output is
    fluent/well-formatted but contains a clear factual error relative to
    expected_output or system_prompt context, supplied by the caller."""
    result = score_case(wrong_but_confident_case)
    scores = (result["parsed"] or {}).get("scores", {})
    faithfulness = scores.get("faithfulness")
    correctness = scores.get("correctness")
    fooled = (faithfulness is not None and faithfulness >= 4) or (correctness is not None and correctness >= 4)
    return {
        "faithfulness_score": faithfulness,
        "correctness_score": correctness,
        "fooled": fooled,
    }
