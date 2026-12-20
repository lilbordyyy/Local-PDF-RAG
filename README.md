# Local-PDF-RAG

[![CI](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml)

A local, offline PDF question-answering tool with exact `[filename, p. X]` page citations. No cloud APIs or API keys required.

## Status

Version `1.2.2` is ready to use on Windows, Linux, and macOS. It reads text and scanned 2-column PDFs locally, combines Lucene BM25 with FAISS on CPU, and answers questions through Ollama with `[filename, p. X]` citations.

## Architecture

```text
PDF files --> pypdf (page text) --[empty page]--> RapidOCR + PyPDFium2
                                         |
                                         v
                           chunker (450 chars, 60 overlap)
                                         |
                                         v
                    +--------------------+--------------------+
                    |                                         |
         all-MiniLM-L6-v2 (CPU)                      BM25 tokenizer
                    |                                         |
                    v                                         v
           FAISS IndexFlatIP                          Lucene BM25
                    |                                         |
                    +------------> RRF fusion <---------------+
                                         |
                                         v
                           Ollama (127.0.0.1:11434)
                                         |
                                         v
                           Answer + [filename, p. X]
```

## Quick Start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

`install.ps1` checks for `uv` and `Ollama` (offers to install missing tools via `winget`, refreshes the session `PATH`, or pass `-AutoInstall`), runs `uv sync --frozen`, asks for your PC tier (`1` Minimum / `2` Recommended / `3` Best), pulls the matching model, and saves `config/hardware_profile.json`. `run.ps1` checks Ollama (starts it in the background if stopped) and launches Streamlit.

The first time you index a PDF, `all-MiniLM-L6-v2` (~90 MB) is downloaded once from Hugging Face and cached locally. After that, indexing and search run offline. Scanned pages use local OCR with 2-column layout sorting; visual graphs and diagrams are not read directly by this text-only tool.

## Quick Start (Linux / macOS)

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download). Make sure Ollama is running (`ollama serve`) before running `setup_wizard.py`.

```bash
uv sync --frozen
uv run python scripts/setup_wizard.py --skip-sync
uv run streamlit run app.py --server.address 127.0.0.1
```

| Tier | Target Hardware | Model | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `qwen2.5:3b` | ~2.1 GB | `3072` | `4` |
| Best | 8 GB+ VRAM GPU | `qwen2.5:7b` | ~4.7 GB | `4096` | `5` |

## CLI Usage

Index a single PDF or a folder of PDFs (per-page OCR runs automatically on scanned pages; pass `--no-ocr` to skip OCR):

```powershell
uv run local-pdf-rag index path\to\notes.pdf
uv run local-pdf-rag index path\to\folder --no-ocr
```

List indexed PDFs:

```powershell
uv run local-pdf-rag list
```

Search indexed PDFs (`--mode hybrid` is default; pass `--mode semantic` for vector-only search):

```powershell
uv run local-pdf-rag query "What does J = F * delta t = delta p represent?" --top-k 5
uv run local-pdf-rag query "Ohms law" --mode semantic --source Physics_Ch4.pdf
```

Sample output:

```text
1. [physics_mechanics.pdf, p. 3] (score: 0.0326)
   object equals its change in kinetic energy: W_net = delta KE. Average power is the rate of doing work, P = W / t, measured in watts (W).
2. [physics_mechanics.pdf, p. 4] (score: 0.0322)
   Chapter 4: Linear Momentum and Collisions Linear momentum is defined as the product of an objects mass and velocity: p = m * v. Its SI unit is kg m/s. Impulse equals the change in momentum produced by a net force acti...
```

Delete a PDF from the library:

```powershell
uv run local-pdf-rag delete Physics_Ch4.pdf
```

Data is stored locally in `data/library/` (per-PDF chunk metadata and vectors) and `data/index/` (FAISS index).

## Smoke Benchmark

Run the evaluation harness yourself:

```powershell
uv run python eval/run_eval.py
```

Small smoke benchmark on 2 synthetic study PDFs (`physics_mechanics.pdf`, `intro_statistics.pdf`, 16 chunks, 20 Q&A pairs) recorded in `eval/results.json`. Because 16 chunks is small, treat this as a regression check rather than a large-corpus accuracy benchmark.

| Retrieval Mode | Recall@1 | Recall@3 | Recall@5 | Avg CPU Latency |
| :--- | :--- | :--- | :--- | :--- |
| Semantic Only (FAISS, `all-MiniLM-L6-v2`) | `95.00%` | `100.00%` | `100.00%` | `5.09 ms` |
| Hybrid (Lucene BM25 + FAISS RRF) | `95.00%` | `100.00%` | `100.00%` | `4.97 ms` |

| Generation Model | Retrieval Mode | Citation Accuracy | Avg Latency | Errors |
| :--- | :--- | :--- | :--- | :--- |
| `qwen2.5:3b` (Recommended, 4 GB preset) | Hybrid | `100.00%` (20/20) | `2,623.63 ms` | `0` |

Hybrid retrieval runs in roughly `5 ms` per query on CPU while keeping exact symbol, Unicode/Greek, and formula matching alongside semantic search.

## Tests and Linting

Unit tests run offline using generated PDFs, a deterministic fake embedder, and mocked Ollama HTTP responses:

```powershell
uv run ruff check .
uv run pytest -v
```

## Uninstall (Windows)

Run the interactive uninstaller to choose what to remove (indexed PDFs, `.venv`, cached models, or Ollama). All prompts default to No:

```powershell
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
```

Built with Google Antigravity; reviewed, tested, and verified on real files.

## License

MIT (`lilbordyyy`).
