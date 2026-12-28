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

## Day Shift Mode
- **Scope:** This repository only; never read, search, or edit external vaults (`Antigravity-Brain`, `Personal`, `Study`) or unrelated repositories.
- **No Copilot Delegation (`no copilot`):** Execute all auditing, coding, debugging, and testing directly inside Antigravity. Never invoke `copilot.cmd` or assign `@copilot`.
- **Scout Mode (`/day-scout`):** Read-only audit plus prior-art check (`gh search repos` and `search_web`). Open at most 3 issues per repo using the Issue Polish Standard (capitalized prefix, max 2 labels: `<type>` + `proposal`, short `**Problem:**` / `**Goal:**` / `**Done when:**` / `**Scope/Constraints:**` body). Zero code edits and zero PRs.
- **Builder Mode (`/day-build`):** Execute up to 3 open `day-shift` issues in sequence per run. Use 1 short-lived branch and 1 Draft PR (`Closes #N`) per issue, run all local tests, linters, and Privacy Gate checks, allow at most 2 fix retries per issue, include exact `**Verification:**` output in the PR body, and never merge or push directly to `main`.
