# Job Application Copilot — Stage 1 (Local LM Studio)

A practical, framework-free Python project for learning **real Agentic AI engineering** using a local model in **LM Studio**.

Instead of starting with brittle browser automation, Stage 1 builds the foundation every production AI app needs:
1. **Strict Structured Extraction** (`schemas.py`) — turning raw JDs and resumes into validated Pydantic objects.
2. **Resilient Local-LLM Client** (`llm.py`) — handles LM Studio OpenAI-compatible endpoints, auto-detects the loaded model, strips `<think>` tags / markdown fences, falls back gracefully if strict `json_schema` is rejected, and runs a **self-repair retry loop** on Pydantic `ValidationError`s.
3. **Deterministic Grounding Verification** (`analyzer.py`) — every `evidence_quote` claimed by the LLM is verified verbatim in Python against the raw resume. Any fabricated quote is flagged immediately.
4. **Telemetry & Testing** (`cli.py`, `tests/test_stage1.py`) — tracks latency, attempts, and token counts per step.

---

## Quickstart (with LM Studio on your machine)

1. **Install dependencies** (using `uv` or `pip`):
   ```bash
   uv sync --extra dev
   # or with pip:
   # python -m venv .venv && source .venv/bin/activate
   # pip install -e ".[dev]"
   ```

2. **Start LM Studio's Local Server**:
   - Load an instruction-tuned model (e.g., Qwen 2.5 / Qwen 3, Llama 3.1/3.2, or Mistral 7B+ Instruct).
   - Open the **Developer** tab -> **Local Server** -> click **Start Server** (default: `http://localhost:1234/v1`).

3. **Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Leave `LM_STUDIO_MODEL=` blank to auto-detect the first loaded model, or set it to your model's exact ID. If you enabled API key auth in LM Studio, put it in `LM_STUDIO_API_KEY`.

4. **Run Stage 1**:
   ```bash
   # Offline smoke test (no LM Studio required)
   uv run job-copilot --mock

   # Live run against your local LM Studio server
   uv run job-copilot

   # With your own files
   uv run job-copilot --resume path/to/my_resume.txt --jd path/to/jd.txt
   ```

5. **Run unit tests**:
   ```bash
   uv run pytest
   ```

---

## Project Layout

```
job-copilot/
├── data/
│   ├── sample_resume.txt
│   └── sample_jd.txt
├── src/job_copilot/
│   ├── config.py      # LM Studio environment config
│   ├── schemas.py     # Pydantic data contracts
│   ├── llm.py         # OpenAI-compatible LM Studio client + repair loop + mock mode
│   ├── analyzer.py    # 3-step pipeline + deterministic quote verifier
│   └── cli.py         # CLI runner + JSON report export
└── tests/
    └── test_stage1.py # Deterministic unit tests
```

## Roadmap

- **Stage 1 (Done):** Structured extraction, match scoring, deterministic quote verification, local LM Studio client.
- **Stage 2:** Grounded resume tailoring + RAG over a personal project/experience knowledge base + tool calling (e.g., fetch JD/company details).
- **Stage 3:** Critic/Verifier reflection loop + automated eval suite (15–20 real JDs) measuring grounding rate, latency, and model quality comparisons.
- **Stage 4:** Human-in-the-loop state machine (approve/edit drafts, SQLite persistence, PDF export, application tracker).
- **Stage 5 (Optional):** Playwright-assisted form pre-fill that stops right before Submit.
