# Contributing

Thanks for helping improve Local-PDF-RAG. Issues, bug reports, and PRs are welcome — open an Issue first for bigger changes, and mention if you used AI tools.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --dev
```

## Before Opening a PR

1. Run the linter and offline tests:
   ```bash
   uv run ruff check .
   uv run pytest -v
   ```
2. Keep unit tests offline (use synthetic PDFs and mocked Ollama responses, no live network calls).
3. Do not commit personal PDFs, `data/` index files, local paths, or secrets.
4. Keep PowerShell scripts (`.ps1`) compatible with Windows PowerShell 5.1+.
5. Write clear commit messages and explain what changed in your PR description.
