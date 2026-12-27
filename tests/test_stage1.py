"""Deterministic tests for Stage 1 (no live LLM required)."""

from job_copilot.analyzer import (
    compute_weighted_score,
    run_stage1_pipeline,
    verify_match_report,
    verify_quote_in_resume,
)
from job_copilot.config import normalize_base_url
from job_copilot.llm import MockLLMClient, extract_json_text
from job_copilot.schemas import MatchReport, RequirementMatch


SAMPLE_RESUME = (
    "Built async FastAPI microservices processing 40k+ daily transactions in Python.\n"
    "Optimized PostgreSQL indexes and connection pooling, cutting p95 latency from 620ms to 140ms."
)


def test_extract_json_text_strips_think_and_fences() -> None:
    raw = """<think>
Let me carefully analyze this resume...
</think>
Here is the output:
```json
{"role_title": "Backend Engineer", "company": "Acme"}
```
Hope that helps!"""
    assert extract_json_text(raw) == '{"role_title": "Backend Engineer", "company": "Acme"}'


def test_verify_quote_handles_whitespace_and_case() -> None:
    quote = "built async fastapi microservices   processing 40k+ daily transactions in python."
    assert verify_quote_in_resume(quote, SAMPLE_RESUME) is True
    assert verify_quote_in_resume("Led a Kubernetes migration of 200 nodes.", SAMPLE_RESUME) is False
    assert verify_quote_in_resume(None, SAMPLE_RESUME) is False


def test_compute_weighted_score() -> None:
    matches = [
        RequirementMatch(
            requirement="Python",
            importance="must_have",
            status="matched",
            evidence_quote="Python",
            reasoning="Matched",
        ),
        RequirementMatch(
            requirement="Docker",
            importance="must_have",
            status="missing",
            evidence_quote=None,
            reasoning="Missing",
        ),
        RequirementMatch(
            requirement="Redis",
            importance="nice_to_have",
            status="partial",
            evidence_quote="Redis",
            reasoning="Partial",
        ),
    ]
    # Possible: 2 + 2 + 1 = 5. Earned: 2.0 + 0.0 + 0.5 = 2.5 -> 50.0%
    assert compute_weighted_score(matches) == 50.0


def test_verify_match_report_flags_hallucinated_quote() -> None:
    report = MatchReport(
        role_title="Backend Engineer",
        company="Acme",
        overall_fit_score=85,
        recommendation="strong_apply",
        requirement_matches=[
            RequirementMatch(
                requirement="FastAPI",
                importance="must_have",
                status="matched",
                evidence_quote="Built async FastAPI microservices processing 40k+ daily transactions in Python.",
                reasoning="Found verbatim.",
            ),
            RequirementMatch(
                requirement="Kubernetes",
                importance="must_have",
                status="matched",
                evidence_quote="Deployed 30 services on Kubernetes.",
                reasoning="LLM hallucinated this quote.",
            ),
        ],
        top_strengths=["FastAPI"],
        skill_gaps=[],
        summary="Test report.",
    )
    verified = verify_match_report(report, SAMPLE_RESUME)
    assert verified.grounding_rate == 0.5
    assert verified.hallucinated_quotes == ["Deployed 30 services on Kubernetes."]
    assert verified.requirement_matches[0]["evidence_verified"] is True
    assert verified.requirement_matches[1]["evidence_verified"] is False


def test_end_to_end_mock_pipeline() -> None:
    from pathlib import Path

    raw_resume = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    raw_jd = Path("data/sample_jd.txt").read_text(encoding="utf-8")
    llm = MockLLMClient()

    result = run_stage1_pipeline(llm=llm, raw_jd=raw_jd, raw_resume=raw_resume)

    assert result.verified_report.grounding_rate == 1.0
    assert result.verified_report.hallucinated_quotes == []
    assert result.verified_report.deterministic_weighted_score == 75.0
    assert len(llm.stats.calls) == 3


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://26.154.78.113:1234") == "http://26.154.78.113:1234/v1"
    assert normalize_base_url("http://26.154.78.113:1234/") == "http://26.154.78.113:1234/v1"
    assert normalize_base_url("http://26.154.78.113:1234/v1/") == "http://26.154.78.113:1234/v1"
