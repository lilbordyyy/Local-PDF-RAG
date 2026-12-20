# local-pdf-rag

A local, offline PDF question-answering tool with page citations. No cloud APIs or API keys required.

## Status

Milestone 3 (`v0.3.0`): synthetic study PDFs (`eval/sample_docs/`), ground-truth Q&A dataset (`eval/qa_dataset.json`), evaluation harness (`eval/run_eval.py`), and baseline CPU retrieval benchmarks (`eval/results.json`).

## Architecture

```text
PDF files --> pypdf (page text) --> chunker (450 chars, 60 overlap)
                                         |
                                         v
                           all-MiniLM-L6-v2 (CPU)
                                         |
                                         v
                      data/library/ + data/index/ (FAISS)
                                         |
                                         v
Question --> FAISS top-k search --> Ollama (localhost:11434) --> Answer + [filename, p. X]
```

## Benchmarks

Run the evaluation harness yourself:

```powershell
uv run python eval/run_eval.py
```

Baseline results on 2 synthetic study PDFs (`physics_mechanics.pdf`, `intro_statistics.pdf`, 16 chunks, 16 Q&A pairs) recorded in `eval/results.json`:

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Embedding model | `all-MiniLM-L6-v2` | Forced to CPU |
| Retrieval Recall@3 | `100.00%` | 16 / 16 questions |
| Retrieval Recall@5 | `100.00%` | 16 / 16 questions |
| Avg CPU retrieval latency | `5.69 ms` | After 1-query warm-up |
| Citation accuracy (`qwen2.5:1.5b`) | Pending | Ollama not running on benchmark PC |
| Citation accuracy (`qwen2.5:3b`) | Pending | Ollama not running on benchmark PC |

## Setup (Windows)

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download).

```powershell
.\install.ps1
```

The installer checks `uv` and `ollama`, asks for your PC tier (`1` Minimum / `2` Recommended / `3` Best), installs Python dependencies, pulls the matching model, and saves `config/hardware_profile.json`.

| Tier | Target Hardware | Model | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `qwen2.5:3b` | ~2.1 GB | `3072` | `4` |
| Best | 8 GB+ VRAM GPU | `qwen2.5:7b` | ~4.7 GB | `4096` | `5` |

## Web UI

```powershell
uv run streamlit run app.py
```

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
