"""
Config via environment variables only. No secrets hardcoded.

Generator and judge models are configured INDEPENDENTLY on purpose: using
the same model family for both risks self-enhancement bias (a model rating
its own outputs, or outputs from its own family, more favorably). Default
here uses different model families to mitigate that out of the box.
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")

    # Model under test (the thing being judged / the generator config A vs B)
    generator_model: str = os.environ.get("GENERATOR_MODEL", "claude-sonnet-4-6")

    # Judge model. Intentionally a different family/provider where possible
    # to reduce self-enhancement bias. If you only have Anthropic access,
    # at minimum use a different model SIZE/generation than the generator
    # and treat the validation step (judge_validation.py) as load-bearing.
    judge_model: str = os.environ.get("JUDGE_MODEL", "claude-opus-4-7")
    judge_provider: str = os.environ.get("JUDGE_PROVIDER", "anthropic")  # anthropic | openai

    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")

    judging_mode: str = os.environ.get("JUDGING_MODE", "pointwise")  # pointwise | pairwise

    log_path: str = os.environ.get("JUDGE_LOG_PATH", "./reports/judge_calls.jsonl")


settings = Settings()
