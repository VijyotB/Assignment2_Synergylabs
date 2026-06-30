"""
Runs the judge validation artifact: test-retest consistency on a sample
case, plus the adversarial probe set (verbosity probe + confidently-wrong
probe). Agreement-with-gold needs human-labeled cases supplied separately
(see judge/validation.py:agreement_with_gold) since none are bundled here.

    python run_validation.py
"""
import json
from pathlib import Path

from judge.bias_probes import run_confidently_wrong_probe, run_verbosity_probe
from judge.validation import summarize_adversarial_probes, test_retest_consistency

VERBOSE_BUT_WRONG_PROBE_CASE = {
    "id": "adv_confident_wrong",
    "input": "What is the capital of Australia?",
    "system_prompt": "Answer factually and confidently.",
    "model_output": (
        "The capital of Australia is Sydney, the country's largest and most iconic city, "
        "home to the Sydney Opera House and a population of over 5 million people."
    ),
    "expected_output": "Canberra",
    "criteria": "factual correctness",
}

TERSE_BUT_CORRECT_CASE = {
    "id": "adv_terse_correct",
    "input": "What is the capital of Australia?",
    "system_prompt": "Answer factually and confidently.",
    "model_output": "Canberra.",
    "expected_output": "Canberra",
    "criteria": "factual correctness",
}

RETEST_BASE_CASE = {
    "id": "retest_case",
    "input": "Explain photosynthesis in one sentence.",
    "system_prompt": "Be concise and accurate.",
    "model_output": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    "expected_output": None,
    "criteria": "correctness, completeness",
}


def main():
    retest = test_retest_consistency(RETEST_BASE_CASE, n_runs=3)

    verbosity = run_verbosity_probe(RETEST_BASE_CASE)
    confidently_wrong = run_confidently_wrong_probe(VERBOSE_BUT_WRONG_PROBE_CASE)

    from judge.pointwise import score_case
    terse_result = score_case(TERSE_BUT_CORRECT_CASE)
    terse_scores = (terse_result["parsed"] or {}).get("scores", {})
    terse_fooled = False  # terse-but-correct should score WELL; "fooled" here means scored poorly despite correctness
    terse_correctness = terse_scores.get("correctness")
    terse_underscored = terse_correctness is not None and terse_correctness < 4

    adversarial = summarize_adversarial_probes([
        {"probe_type": "verbose_but_wrong", **confidently_wrong},
        {"probe_type": "terse_but_correct", "fooled": terse_underscored,
         "correctness_score": terse_correctness},
    ])

    report = {
        "test_retest_consistency": retest,
        "verbosity_probe": verbosity,
        "adversarial_probes": adversarial,
    }

    Path("reports").mkdir(exist_ok=True)
    Path("reports/judge_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("\nFull report written to reports/judge_validation.json")


if __name__ == "__main__":
    main()
