"""OpenAI-compatible LLM client tuned for local LM Studio models.

Key AI engineering patterns demonstrated here:
1. Structured outputs via JSON Schema (`response_format`), with automatic fallback
   for local models/servers that reject strict `json_schema`.
2. Output sanitization: stripping `<think>...</think>` blocks (common in reasoning
   models like DeepSeek-R1/Qwen3) and markdown code fences.
3. Self-repair loop: if Pydantic validation fails, feed the exact ValidationError
   back to the model so it can fix its own output.
4. Telemetry: capture latency and token usage on every call.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from job_copilot.config import Settings

T = TypeVar("T", bound=BaseModel)


@dataclass
class CallTelemetry:
    step_name: str
    model: str
    latency_seconds: float
    attempts: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    used_schema_fallback: bool = False


@dataclass
class LLMRunStats:
    calls: list[CallTelemetry] = field(default_factory=list)

    @property
    def total_latency_seconds(self) -> float:
        return round(sum(c.latency_seconds for c in self.calls), 2)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(c.prompt_tokens or 0 for c in self.calls)

    @property
    def total_completion_tokens(self) -> int:
        return sum(c.completion_tokens or 0 for c in self.calls)


class StructuredLLMClient(Protocol):
    stats: LLMRunStats

    def generate_structured(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        ...


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def extract_json_text(raw_text: str) -> str:
    """Clean common local-model quirks (<think> tags, markdown fences, prose around JSON)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # If the model added brief text before/after the JSON object, slice the outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class LMStudioClient:
    """Raw OpenAI-SDK client targeting a local LM Studio server."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_seconds,
        )
        self.model = settings.model or self._detect_first_model()
        self.stats = LLMRunStats()

    def _detect_first_model(self) -> str:
        """Query /v1/models on LM Studio so the user doesn't have to copy-paste long IDs."""
        try:
            models = self.client.models.list()
        except Exception as exc:
            raise RuntimeError(
                f"Could not connect to LM Studio at {self.settings.base_url}. "
                "Make sure LM Studio's Local Server is running (or pass --mock to test offline)."
            ) from exc

        if not models.data:
            raise RuntimeError(
                f"Connected to LM Studio at {self.settings.base_url}, but no model is loaded. "
                "Load a model in LM Studio and try again."
            )
        # Skip embedding models (e.g. text-embedding-nomic-embed-text-v1.5) when picking a chat model
        for entry in models.data:
            if "embed" not in entry.id.lower():
                return entry.id
        return models.data[0].id

    def generate_structured(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        json_schema = schema.model_json_schema()
        schema_prompt = (
            f"{system_prompt}\n\n"
            "Respond ONLY with a single valid JSON object matching this JSON Schema. "
            "Do not include markdown commentary outside the JSON.\n"
            f"JSON Schema:\n{json.dumps(json_schema, indent=2)}"
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": schema_prompt},
            {"role": "user", "content": user_prompt},
        ]

        start_time = time.perf_counter()
        use_strict_schema = True
        used_fallback = False
        prompt_tokens = 0
        completion_tokens = 0
        has_usage = False

        last_error: Exception | None = None
        max_attempts = self.settings.max_retries + 1

        for attempt in range(1, max_attempts + 1):
            request_kwargs: dict = {
                "model": self.model,
                "messages": messages,
                "temperature": self.settings.temperature,
            }
            if use_strict_schema:
                request_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": False,  # Many local backends reject strict=True with optional/null fields
                        "schema": json_schema,
                    },
                }

            try:
                response = self.client.chat.completions.create(**request_kwargs)
            except BadRequestError:
                if use_strict_schema:
                    # Fallback for LM Studio models/templates that don't support response_format json_schema
                    use_strict_schema = False
                    used_fallback = True
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.settings.temperature,
                    )
                else:
                    raise

            if response.usage:
                has_usage = True
                prompt_tokens += response.usage.prompt_tokens or 0
                completion_tokens += response.usage.completion_tokens or 0

            raw_content = response.choices[0].message.content or ""
            json_text = extract_json_text(raw_content)

            try:
                parsed = schema.model_validate_json(json_text)
                self.stats.calls.append(
                    CallTelemetry(
                        step_name=step_name,
                        model=self.model,
                        latency_seconds=round(time.perf_counter() - start_time, 2),
                        attempts=attempt,
                        prompt_tokens=prompt_tokens if has_usage else None,
                        completion_tokens=completion_tokens if has_usage else None,
                        used_schema_fallback=used_fallback,
                    )
                )
                return parsed
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < max_attempts:
                    # Self-repair turn: feed the exact validation error back to the model
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response failed JSON/schema validation with this error:\n"
                                f"{exc}\n\n"
                                "Please return ONLY the corrected valid JSON object matching the schema."
                            ),
                        }
                    )

        raise RuntimeError(
            f"Step '{step_name}' failed validation after {max_attempts} attempts. Last error: {last_error}"
        )


class MockLLMClient:
    """Deterministic offline client so you can test the pipeline & verifier without LM Studio running."""

    def __init__(self) -> None:
        self.model = "mock-local-model"
        self.stats = LLMRunStats()

    def generate_structured(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        start_time = time.perf_counter()
        name = schema.__name__

        if name == "JobDescription":
            payload = {
                "role_title": "Senior Backend & AI Engineer",
                "company": "Northstar Fintech",
                "seniority": "senior",
                "years_experience_required": 4,
                "must_have_skills": [
                    "Python",
                    "FastAPI",
                    "PostgreSQL",
                    "LLM API integration",
                    "Docker",
                ],
                "nice_to_have_skills": ["Kubernetes", "Evaluation frameworks (evals)"],
                "key_responsibilities": [
                    "Build production Python/FastAPI backend APIs",
                    "Design reliable LLM pipelines with structured outputs",
                    "Optimize PostgreSQL queries and data ingestion",
                ],
            }
        elif name == "CandidateProfile":
            payload = {
                "full_name": "Aarav Mehta",
                "total_years_experience": 3.5,
                "skills": [
                    "Python",
                    "FastAPI",
                    "PostgreSQL",
                    "Redis",
                    "Docker",
                    "OpenAI API",
                    "Pytest",
                ],
                "experiences": [
                    {
                        "organization": "PayPulse Technologies",
                        "role": "Software Engineer (Backend)",
                        "duration": "2023 - Present",
                        "highlights": [
                            "Built async FastAPI microservices processing 40k+ daily transactions in Python.",
                            "Optimized PostgreSQL indexes and connection pooling, cutting p95 latency from 620ms to 140ms.",
                            "Containerized 6 backend services with Docker and automated CI checks with pytest.",
                        ],
                    },
                    {
                        "organization": "Personal AI Projects",
                        "role": "Builder",
                        "duration": "2024 - Present",
                        "highlights": [
                            "Built a support ticket classifier using structured JSON outputs via the OpenAI API.",
                        ],
                    },
                ],
            }
        elif name == "MatchReport":
            payload = {
                "role_title": "Senior Backend & AI Engineer",
                "company": "Northstar Fintech",
                "overall_fit_score": 78,
                "recommendation": "apply",
                "requirement_matches": [
                    {
                        "requirement": "Python",
                        "importance": "must_have",
                        "status": "matched",
                        "evidence_quote": "Built async FastAPI microservices processing 40k+ daily transactions in Python.",
                        "reasoning": "Demonstrates production Python usage at scale.",
                    },
                    {
                        "requirement": "FastAPI",
                        "importance": "must_have",
                        "status": "matched",
                        "evidence_quote": "Built async FastAPI microservices processing 40k+ daily transactions in Python.",
                        "reasoning": "Direct experience building FastAPI microservices.",
                    },
                    {
                        "requirement": "PostgreSQL",
                        "importance": "must_have",
                        "status": "matched",
                        "evidence_quote": "Optimized PostgreSQL indexes and connection pooling, cutting p95 latency from 620ms to 140ms.",
                        "reasoning": "Strong production PostgreSQL tuning experience.",
                    },
                    {
                        "requirement": "LLM API integration",
                        "importance": "must_have",
                        "status": "partial",
                        "evidence_quote": "Built a support ticket classifier using structured JSON outputs via the OpenAI API.",
                        "reasoning": "Has hands-on project experience, though not yet at production company scale.",
                    },
                    {
                        "requirement": "Docker",
                        "importance": "must_have",
                        "status": "matched",
                        "evidence_quote": "Containerized 6 backend services with Docker and automated CI checks with pytest.",
                        "reasoning": "Directly used Docker for backend service containerization.",
                    },
                    {
                        "requirement": "Kubernetes",
                        "importance": "nice_to_have",
                        "status": "missing",
                        "evidence_quote": None,
                        "reasoning": "Kubernetes is not mentioned anywhere in the resume.",
                    },
                    {
                        "requirement": "Evaluation frameworks (evals)",
                        "importance": "nice_to_have",
                        "status": "missing",
                        "evidence_quote": None,
                        "reasoning": "No LLM evaluation framework experience is listed.",
                    },
                ],
                "top_strengths": [
                    "Proven Python & FastAPI microservice engineering (40k+ daily transactions).",
                    "Measurable PostgreSQL performance tuning (p95 latency 620ms -> 140ms).",
                    "Hands-on Docker containerization and CI testing.",
                ],
                "skill_gaps": [
                    "Production-scale LLM API deployment (currently personal project level).",
                    "Kubernetes orchestration (nice-to-have).",
                    "Formal LLM evaluation frameworks (nice-to-have).",
                ],
                "summary": (
                    "Strong backend match covering 4 of 5 must-have skills with concrete metrics. "
                    "Position your personal LLM project clearly and highlight production reliability. "
                    "Worth applying even though seniority is slightly above 3.5 years."
                ),
            }
        else:
            raise ValueError(f"MockLLMClient does not define a fixture for schema '{name}'.")

        parsed = schema.model_validate(payload)
        self.stats.calls.append(
            CallTelemetry(
                step_name=step_name,
                model=self.model,
                latency_seconds=round(time.perf_counter() - start_time, 4),
                attempts=1,
            )
        )
        return parsed
