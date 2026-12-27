"""Pydantic schemas defining the structured contracts for Stage 1.

Why strict schemas matter in agentic AI:
LLMs output free-form text, which breaks downstream code. By defining exact
Pydantic contracts, we turn messy documents (JDs, resumes) into validated,
typed Python objects that we can verify, score, store, and test reliably.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class JobDescription(BaseModel):
    """Structured representation extracted from a raw job description."""

    role_title: str = Field(description="Normalized job title, e.g. 'Backend Engineer'.")
    company: str = Field(default="Unknown", description="Company name if stated.")
    seniority: Literal["intern", "junior", "mid", "senior", "staff", "lead", "unspecified"] = Field(
        default="unspecified",
        description="Expected seniority level.",
    )
    years_experience_required: int | None = Field(
        default=None,
        description="Minimum years of experience requested, or null if not specified.",
    )
    must_have_skills: list[str] = Field(
        description="Explicitly required technical skills, tools, or competencies."
    )
    nice_to_have_skills: list[str] = Field(
        default_factory=list,
        description="Preferred or bonus skills."
    )
    key_responsibilities: list[str] = Field(
        description="Core responsibilities (concise, 1 short phrase per item)."
    )


class CandidateExperience(BaseModel):
    """A single work or project entry extracted from a resume."""

    organization: str
    role: str
    duration: str = Field(default="unspecified")
    highlights: list[str] = Field(
        description="Concrete accomplishments copied or closely grounded in the resume."
    )


class CandidateProfile(BaseModel):
    """Structured representation extracted from a candidate's raw resume."""

    full_name: str = Field(default="Candidate")
    total_years_experience: float | None = Field(
        default=None,
        description="Estimated total relevant years of experience, or null if unclear.",
    )
    skills: list[str] = Field(
        description="Skills, languages, frameworks, and tools explicitly listed in the resume."
    )
    experiences: list[CandidateExperience] = Field(
        default_factory=list,
        description="Work history and major projects."
    )


class RequirementMatch(BaseModel):
    """Assessment of a single job requirement against the candidate's resume."""

    requirement: str = Field(description="The requirement taken from the job description.")
    importance: Literal["must_have", "nice_to_have"]
    status: Literal["matched", "partial", "missing"]
    evidence_quote: str | None = Field(
        default=None,
        description=(
            "Exact verbatim quote copied directly from the RAW RESUME supporting this match. "
            "Must be null if status is 'missing'."
        ),
    )
    reasoning: str = Field(description="Brief 1-sentence explanation of the judgment.")
    # Populated deterministically by Python AFTER the LLM responds (not trusted from LLM):
    evidence_verified: bool | None = Field(
        default=None,
        exclude=True,
        description="Set by deterministic verifier: True if evidence_quote exists in raw resume.",
    )


class MatchReport(BaseModel):
    """Full evaluation output combining LLM judgment with deterministic verification."""

    role_title: str
    company: str
    overall_fit_score: int = Field(
        ge=0,
        le=100,
        description="Overall role fit score from 0 to 100.",
    )
    recommendation: Literal["strong_apply", "apply", "stretch", "skip"]
    requirement_matches: list[RequirementMatch]
    top_strengths: list[str] = Field(
        description="Top 2-4 grounded strengths for this specific role."
    )
    skill_gaps: list[str] = Field(
        description="Most important missing or weak requirements."
    )
    summary: str = Field(
        description="Concise 2-3 sentence honest recommendation for the candidate."
    )


class VerifiedMatchOutput(BaseModel):
    """Final Stage 1 output including Python-computed grounding metrics."""

    role_title: str
    company: str
    overall_fit_score: int
    recommendation: Literal["strong_apply", "apply", "stretch", "skip"]
    deterministic_weighted_score: float = Field(
        description="Score computed by Python from requirement statuses (must_have=2, nice_to_have=1)."
    )
    grounding_rate: float = Field(
        description="Fraction (0.0-1.0) of non-missing matches whose quote was verified verbatim in the resume."
    )
    hallucinated_quotes: list[str] = Field(
        default_factory=list,
        description="Quotes the LLM claimed existed in the resume that failed verbatim verification.",
    )
    requirement_matches: list[dict]
    top_strengths: list[str]
    skill_gaps: list[str]
    summary: str
