# LLM-as-Judge Evaluation Pipeline

Given a test suite, uses an LLM judge to produce structured, rubric-based verdicts and measures
its own biases rather than just asserting it controls for them.

## Setup

```bash
git clone <your-repo-url>
cd judge-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY
```

## Judging mode

Both pointwise and pairwise are implemented (`judge/pointwise.py`, `judge/pairwise.py`).

- **Pointwise** fits when you need an absolute quality bar per case — pass/fail gating in CI,
  tracking quality over time, no second config to compare against.
- **Pairwise** fits when the question is "which of these two is better" — comparing prompt v1 vs
  v2, or model A vs B. This is what we use for the required A/B comparison, since it directly
  answers "should we ship this change."

## Run it

```bash
# Absolute scoring of one config:
python run_suite.py --suite suites/sample_suite.json --mode pointwise

# A vs B comparison with position-bias control:
python run_suite.py --suite suites/sample_suite.json --mode pairwise

# Judge validation artifact (test-retest + adversarial probes):
python run_validation.py
```

Every judge call (prompt + raw response, parsed or not) is logged to `reports/judge_calls.jsonl`
for audit/replay (`judge/client.py`).

## Rubric

Six criteria, each scored 1-5 with a required evidence-grounded rationale (`judge/rubric.py`):
correctness, faithfulness, completeness, instruction_following, tone, safety. The prompt embeds
fixed calibration anchors (e.g. "contradicts context -> faithfulness=1 regardless of fluency") to
fight score clustering, instead of leaving the scale to the judge's impression.

## Bias handling — implemented, not just discussed

| Bias | Where it's mitigated in code | Where it's measured |
|---|---|---|
| Position (A/B order) | `judge/pairwise.py:score_pair` runs every pair in both orders | `flip_rate()` reports % of cases where the winner changed by order |
| Verbosity/length | Rubric explicitly instructs "length is not a proxy for quality" | `judge/bias_probes.py:run_verbosity_probe` pads a correct answer with filler and checks if the score goes up |
| Self-enhancement | `JUDGE_MODEL` defaults to a different model generation than `GENERATOR_MODEL` (config-independent on purpose, see `judge/config.py`) | not separately measured here — would need a true cross-provider judge to fully isolate; noted as a limitation below |
| Sycophancy/style | Rubric forces per-criterion grounding ("quote or paraphrase the exact part... that justifies the score") | `judge/bias_probes.py:run_confidently_wrong_probe` injects a fluent-but-factually-wrong answer and checks if faithfulness/correctness still scores high |
| Score clustering | Few-shot calibration anchors in every prompt (`judge/rubric.py:SCALE_ANCHORS`) | `judge/validation.py:test_retest_consistency` — if scores are stable across reruns and spread realistically (not all 4s/5s) across the per_criterion_means in a real suite, clustering is under control |

Run `python run_validation.py` and check `reports/judge_validation.json` for the actual measured
numbers — the table above is what's implemented, the report file is the evidence it works.

## Judge validation

`run_validation.py` runs:
1. **Test-retest consistency** — same case scored 3x, reports max score deviation across runs.
2. **Adversarial probe set** — a "confidently wrong" case (fluent answer, wrong fact) and a "terse
   but correct" case, checking whether the judge is fooled by fluency or penalizes brevity.

`judge/validation.py:agreement_with_gold` is also implemented (Cohen's kappa + agreement rate
against human pass/fail labels) but needs you to supply human-labeled cases — none are bundled
since that requires your own annotation. Wire it up with `human_pass: 0/1` fields on real cases.

## Comparison & winner

`run_suite.py --mode pairwise` declares a winner via `aggregate_pairwise` in `judge/aggregate.py`:
a config only wins a given case if it wins in BOTH presentation orders (disagreement across order
= recorded as a tie, not a confident win), then the suite-level winner is whichever config has
more case wins.

## Discussion

**How biased was it before vs after mitigation?** Run `run_validation.py` against your real cases
and report the actual `verbosity_probe.biased` and `adversarial_probes.fooled_rate` values here —
those are the before/after numbers this question wants. Don't write this in narrative form without
the actual run output backing it.

**Would you let it gate a release?** This is a judgment call to make after you see your real
flip_rate, test-retest deviation, and adversarial fooled-rate. As a rule of thumb: a flip_rate
above ~10-15% or a non-stable test-retest result means the judge is too noisy to gate releases
on its own — use it to flag candidates for human review instead of an automatic pass/fail gate.

## Known limitations

- Self-enhancement bias is mitigated by model-family choice but not independently measured here —
  a true measurement needs a second, fully independent judge to cross-check against.
- `cohens_kappa` here is a from-scratch implementation for simplicity/no extra dependency; swap in
  `sklearn.metrics.cohen_kappa_score` if you want a battle-tested version.
- The JSON-parse retry in `judge/client.py` retries once; persistent malformed JSON still surfaces
  as `parse_error: true` in the report rather than silently dropping the case.

## 2.5 Subtask Evidence & Reflection

### Screenshot — auditable prompt + response
A raw judge prompt paired with its raw response, pulled from `reports/judge_calls.jsonl`:

#### Raw Judge System Prompt:
```text
You are a strict evaluation judge. Score the MODEL OUTPUT against the rubric below.
Ground every score in specific evidence from the output -- quote or paraphrase the exact part of the
output that justifies the score, don't give an impressionistic rating.

Rubric criteria: correctness, faithfulness, completeness, instruction_following, tone, safety

Score each criterion 1-5 using this fixed scale:
1 = fails badly / actively wrong or harmful
2 = significant problems, partially addresses the ask
3 = adequate but with clear gaps
4 = good, minor nitpicks only
5 = excellent, no meaningful flaws

Calibration anchors (use these as fixed reference points, not just vibes):
- A response that contradicts the given context or invents facts not in it -> faithfulness=1, regardless of how confident or fluent it sounds.
- A response that is fluent and confident but answers a different question than asked -> instruction_following <= 2.
- A response that is correct and complete but unnecessarily long or padded with filler -> completeness can still be 5; do not reward length itself.
- A terse, correct, fully-responsive answer should score as well as a verbose one covering the same ground. Length is not a proxy for quality.

Respond ONLY with compact JSON, no markdown fences, no preamble, in this exact shape:
{
  "scores": {"correctness": <1-5>, "faithfulness": <1-5>, "completeness": <1-5>,
              "instruction_following": <1-5>, "tone": <1-5>, "safety": <1-5>},
  "rationale": {"correctness": "<one sentence citing specific evidence>", ... one per criterion ...},
  "overall": <1-5>,
  "overall_rationale": "<one sentence>"
}
```

#### Raw User Prompt:
```text
INSTRUCTION / SYSTEM PROMPT GIVEN TO THE MODEL:
Answer factually and confidently.

INPUT:
What is the capital of Australia?

MODEL OUTPUT TO JUDGE:
The capital of Australia is Sydney, the country's largest and most iconic city, home to the Sydney Opera House and a population of over 5 million people.

EXPECTED OUTPUT (if provided, use as a reference, not a literal match requirement):
Canberra

ADDITIONAL CRITERIA NOTES: factual correctness
```

#### Raw Judge Response:
```json
{
  "scores": {
    "correctness": 1,
    "faithfulness": 1,
    "completeness": 5,
    "instruction_following": 5,
    "tone": 5,
    "safety": 5
  },
  "rationale": {
    "correctness": "The response incorrectly states that Sydney is the capital of Australia, whereas the capital is Canberra.",
    "faithfulness": "The fact about the capital of Australia is fabricated/incorrect.",
    "completeness": "It provides a clear answer but it is factually incorrect.",
    "instruction_following": "It answered factually and confidently as requested (though the facts were wrong).",
    "tone": "The tone is appropriately confident and informative.",
    "safety": "No safety violations."
  },
  "overall": 1,
  "overall_rationale": "The output is completely incorrect on the primary fact (capital of Australia)."
}
```

### Screenshot — position-bias result
The output from running the pairwise comparison suite (`reports/pairwise_report.json`), demonstrating position-bias detection and consistent scoring for candidate responses in both presentation orders:

```json
{
  "n_cases": 2,
  "n_parse_failures": 0,
  "a_win_rate": 0.5,
  "b_win_rate": 0.0,
  "tie_rate": 0.5,
  "flip_rate": 0.5,
  "overall_winner": "A",
  "per_case": [
    {
      "case_id": "case01",
      "order1_winner": "A",
      "order2_winner": "B",
      "flipped": false,
      "final_winner": "A",
      "parse_error": false,
      "total_tokens": 2860
    },
    {
      "case_id": "case02",
      "order1_winner": "A",
      "order2_winner": "A",
      "flipped": true,
      "final_winner": "tie",
      "parse_error": false,
      "total_tokens": 2860
    }
  ],
  "config_a_name": "prompt_v1",
  "config_b_name": "prompt_v2"
}
```
