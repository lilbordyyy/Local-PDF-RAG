# local-pdf-rag

A local, offline PDF question-answering tool with page citations. No cloud APIs or API keys required.

## Status

Milestone 1 (`v0.1.0`): PDF extraction, overlapping chunking, CPU embeddings (`all-MiniLM-L6-v2`), persistent FAISS index, per-PDF add/delete/filter, CLI, and offline tests.

## Install

Requires Python 3.11-3.13 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --dev
```

PyTorch is configured to install from the CPU-only wheel index so GPU VRAM stays free for a local LLM.

## CLI Usage

Index a single PDF or a folder of PDFs:

```powershell
uv run local-pdf-rag index path\to\notes.pdf
uv run local-pdf-rag index path\to\folder
```

List indexed PDFs:

```powershell
uv run local-pdf-rag list
```

Search indexed PDFs (optionally restrict to one or more filenames):

```powershell
uv run local-pdf-rag query "How does Coulomb's law work?" --top-k 5
uv run local-pdf-rag query "Ohms law" --source Physics_Ch4.pdf
```

Delete a PDF from the library:

```powershell
uv run local-pdf-rag delete Physics_Ch4.pdf
```

Data is stored locally in `data/library/` (per-PDF chunk metadata and vectors) and `data/index/` (FAISS index).

## Tests and Linting

Unit tests run offline using generated PDFs and a deterministic fake embedder:

```powershell
uv run ruff check .
uv run pytest -v
```

## License

MIT (`lilbordyyy`).
