"""Command-line entrypoint for Stage 1 of Job Application Copilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from job_copilot.analyzer import run_stage1_pipeline
from job_copilot.config import load_settings
from job_copilot.llm import LMStudioClient, MockLLMClient


def _print_summary(result, stats) -> None:
    report = result.verified_report
    print("=" * 72)
    print(f"ROLE: {report.role_title} @ {report.company}")
    print(f"RECOMMENDATION: {report.recommendation.upper()}")
    print(
        f"FIT SCORE: {report.overall_fit_score}/100 (LLM) | "
        f"{report.deterministic_weighted_score}/100 (Python weighted)"
    )
    print(f"EVIDENCE GROUNDING RATE: {report.grounding_rate * 100:.1f}%")
    if report.hallucinated_quotes:
        print(f"FLAGGED UNVERIFIED QUOTES ({len(report.hallucinated_quotes)}):")
        for q in report.hallucinated_quotes:
            print(f"  - {q}")
    print("=" * 72)

    print("\nREQUIREMENT BREAKDOWN:")
    for row in report.requirement_matches:
        status = row["status"].upper()
        imp = "MUST" if row["importance"] == "must_have" else "NICE"
        ver = row["evidence_verified"]
        badge = "" if ver is None else (" [VERIFIED]" if ver else " [UNVERIFIED]")
        print(f"  [{imp}] {status:<7} | {row['requirement']}{badge}")
        if row.get("evidence_quote"):
            print(f'      quote: "{row["evidence_quote"]}"')
        print(f"      why:   {row['reasoning']}")

    print("\nTOP STRENGTHS:")
    for s in report.top_strengths:
        print(f"  + {s}")

    print("\nSKILL GAPS:")
    for g in report.skill_gaps:
        print(f"  - {g}")

    print(f"\nSUMMARY:\n  {report.summary}")

    print("\nRUN TELEMETRY:")
    for call in stats.calls:
        tokens = (
            f"{call.prompt_tokens} in / {call.completion_tokens} out"
            if call.prompt_tokens is not None
            else "n/a"
        )
        fb = " (schema fallback)" if call.used_schema_fallback else ""
        print(
            f"  - {call.step_name:<15} | {call.latency_seconds:>5.2f}s | "
            f"attempts={call.attempts} | tokens={tokens}{fb}"
        )
    print(f"  TOTAL LATENCY: {stats.total_latency_seconds:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Job Application Copilot - Stage 1 (Extraction, Match Scoring & Quote Verification)"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=Path("data/sample_resume.txt"),
        help="Path to raw resume text file.",
    )
    parser.add_argument(
        "--jd",
        type=Path,
        default=Path("data/sample_jd.txt"),
        help="Path to raw job description text file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/stage1_report.json"),
        help="Where to write the full JSON report.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with built-in mock responses (no LM Studio server needed).",
    )
    args = parser.parse_args()

    raw_resume = args.resume.read_text(encoding="utf-8")
    raw_jd = args.jd.read_text(encoding="utf-8")

    if args.mock:
        llm = MockLLMClient()
        print("Running in --mock mode (no LM Studio connection required).\n")
    else:
        settings = load_settings()
        llm = LMStudioClient(settings)
        print(f"Connected to LM Studio at {settings.base_url} | model: {llm.model}\n")

    result = run_stage1_pipeline(llm=llm, raw_jd=raw_jd, raw_resume=raw_resume)
    _print_summary(result, llm.stats)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_description": result.job_description.model_dump(),
        "candidate_profile": result.candidate_profile.model_dump(),
        "verified_report": result.verified_report.model_dump(),
        "telemetry": {
            "total_latency_seconds": llm.stats.total_latency_seconds,
            "total_prompt_tokens": llm.stats.total_prompt_tokens,
            "total_completion_tokens": llm.stats.total_completion_tokens,
            "calls": [c.__dict__ for c in llm.stats.calls],
        },
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full structured JSON report to: {args.out}")


if __name__ == "__main__":
    main()
