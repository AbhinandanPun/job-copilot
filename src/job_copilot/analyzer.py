"""Stage 1 pipeline: JD extraction -> Resume extraction -> Match scoring -> Grounding verifier.

Key principle:
"Never trust the LLM to grade its own homework when Python can check it deterministically."
After the LLM scores each requirement and quotes evidence from the resume, Python
normalizes both strings and verifies whether each quote actually exists verbatim in
the raw resume text, and computes a deterministic weighted score from the requirement table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from job_copilot.llm import StructuredLLMClient
from job_copilot.schemas import (
    CandidateProfile,
    JobDescription,
    MatchReport,
    RequirementMatch,
    VerifiedMatchOutput,
)

JD_SYSTEM_PROMPT = """You are a precise recruiting analyst.
Extract structured requirements from the job description.
Rules:
- Only include skills/requirements actually stated in the job description.
- Separate required skills (`must_have_skills`) from preferred ones (`nice_to_have_skills`).
- Do not invent or assume missing fields; use null or "unspecified"."""

RESUME_SYSTEM_PROMPT = """You are a precise resume parser.
Extract a structured candidate profile from the raw resume.
Rules:
- Only extract facts explicitly present in the resume.
- Preserve exact metrics, tools, and wording in `highlights`.
- Never fabricate skills, roles, or years of experience."""

MATCH_SYSTEM_PROMPT = """You are a strict, honest career coach evaluating job fit.
Compare the structured job description against the candidate's profile and RAW RESUME.
Rules:
- Evaluate EVERY item in `must_have_skills` (importance="must_have") and `nice_to_have_skills` (importance="nice_to_have").
- For status "matched" or "partial", `evidence_quote` MUST be an exact verbatim substring copied directly from the RAW RESUME (no paraphrasing, no ellipses, no added words).
- For status "missing", `evidence_quote` MUST be null.
- Be honest about gaps; never stretch unrelated experience into a match."""


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for resilient verbatim quote checking."""
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def verify_quote_in_resume(quote: str | None, raw_resume: str) -> bool:
    """Return True if `quote` appears verbatim (modulo whitespace/case) inside `raw_resume`."""
    if not quote or not quote.strip():
        return False
    return normalize_text(quote) in normalize_text(raw_resume)


def compute_weighted_score(matches: list[RequirementMatch]) -> float:
    """Deterministic score from 0-100: must_have weight=2, nice_to_have weight=1.

    Status credit: matched=1.0, partial=0.5, missing=0.0.
    """
    if not matches:
        return 0.0

    weight_map = {"must_have": 2.0, "nice_to_have": 1.0}
    credit_map = {"matched": 1.0, "partial": 0.5, "missing": 0.0}

    earned = sum(weight_map[m.importance] * credit_map[m.status] for m in matches)
    possible = sum(weight_map[m.importance] for m in matches)
    return round((earned / possible) * 100.0, 1) if possible else 0.0


def verify_match_report(report: MatchReport, raw_resume: str) -> VerifiedMatchOutput:
    """Verify every claimed evidence quote against the raw resume text."""
    verified_rows: list[dict] = []
    hallucinated_quotes: list[str] = []
    checked_count = 0
    passed_count = 0

    for item in report.requirement_matches:
        row = item.model_dump()
        if item.status in ("matched", "partial"):
            checked_count += 1
            is_verified = verify_quote_in_resume(item.evidence_quote, raw_resume)
            row["evidence_verified"] = is_verified
            if is_verified:
                passed_count += 1
            elif item.evidence_quote:
                hallucinated_quotes.append(item.evidence_quote)
            else:
                hallucinated_quotes.append(f"<missing quote for '{item.requirement}'>")
        else:
            row["evidence_verified"] = None
        verified_rows.append(row)

    grounding_rate = round(passed_count / checked_count, 3) if checked_count else 1.0
    weighted_score = compute_weighted_score(report.requirement_matches)

    return VerifiedMatchOutput(
        role_title=report.role_title,
        company=report.company,
        overall_fit_score=report.overall_fit_score,
        recommendation=report.recommendation,
        deterministic_weighted_score=weighted_score,
        grounding_rate=grounding_rate,
        hallucinated_quotes=hallucinated_quotes,
        requirement_matches=verified_rows,
        top_strengths=report.top_strengths,
        skill_gaps=report.skill_gaps,
        summary=report.summary,
    )


@dataclass
class Stage1Result:
    job_description: JobDescription
    candidate_profile: CandidateProfile
    verified_report: VerifiedMatchOutput


def run_stage1_pipeline(
    *,
    llm: StructuredLLMClient,
    raw_jd: str,
    raw_resume: str,
) -> Stage1Result:
    """Run the full 3-step Stage 1 pipeline plus deterministic verification."""
    jd = llm.generate_structured(
        step_name="extract_jd",
        system_prompt=JD_SYSTEM_PROMPT,
        user_prompt=f"RAW JOB DESCRIPTION:\n{raw_jd}",
        schema=JobDescription,
    )

    profile = llm.generate_structured(
        step_name="extract_resume",
        system_prompt=RESUME_SYSTEM_PROMPT,
        user_prompt=f"RAW RESUME:\n{raw_resume}",
        schema=CandidateProfile,
    )

    match_prompt = (
        f"STRUCTURED JOB DESCRIPTION:\n{jd.model_dump_json(indent=2)}\n\n"
        f"STRUCTURED CANDIDATE PROFILE:\n{profile.model_dump_json(indent=2)}\n\n"
        f"RAW RESUME (copy exact evidence_quote substrings from here):\n{raw_resume}"
    )
    report = llm.generate_structured(
        step_name="score_match",
        system_prompt=MATCH_SYSTEM_PROMPT,
        user_prompt=match_prompt,
        schema=MatchReport,
    )

    verified = verify_match_report(report, raw_resume)
    return Stage1Result(
        job_description=jd,
        candidate_profile=profile,
        verified_report=verified,
    )
