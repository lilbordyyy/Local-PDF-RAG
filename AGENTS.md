# AGENTS.md

Instructions for Google Antigravity, GitHub Copilot, and other automated coding agents working in this repo.

## Commands (run from repo root)
- **Install dev dependencies:** `uv sync --frozen --dev`
- **Lint:** `uv run ruff check .`
- **Run tests:** `uv run pytest -v`
- **Run single test file:** `uv run pytest tests/test_file.py -v`

## Repo Structure
- `src/local_pdf_rag/` — core ingestion, retrieval, reranking, and LLM library
- `app.py` — Streamlit UI entry point
- `tests/` — pytest unit tests (`conftest.py` + module tests)
- `eval/` — evaluation dataset and runner
- `install.ps1`, `run.ps1`, `uninstall.ps1` — Windows launcher scripts

## Guardrails
- Keep the app **offline-first** (no telemetry or cloud LLM calls by default).
- Keep all `.ps1` scripts compatible with **Windows PowerShell 5.1** (no `??`, `&&`, `||`, or `?:`; pure ASCII).
- Write READMEs and docs in short, plain sentences with no marketing buzzwords.
- Never commit personal names, local machine paths, secrets, or private user PDFs.

## Testing & PR Rules
- Keep each PR focused on one task.
- Add or update `pytest` unit tests for every bug fix or feature change.
- Ensure `uv run ruff check .` and `uv run pytest -v` pass before finishing.
