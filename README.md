# Local-PDF-RAG

[![CI](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml)

A local, offline PDF question-answering tool with exact `[filename, p. X]` page citations. No cloud APIs or API keys required.

## Status

Version `2.0.1` is ready to use on Windows, Linux, and macOS. It reads text, Markdown tables, and scanned PDFs locally, combines `BAAI/bge-small-en-v1.5`, Lucene BM25, and a CPU cross-encoder reranker, and answers in a multi-turn chat UI through Ollama (with Vision page reading on `4 GB+` presets).

## Architecture

```text
PDF files --> pymupdf4llm (Markdown + tables) --[sparse page]--> RapidOCR (table-aware)
                                         |
                                         v
                           chunker (900 chars, 120 overlap)
                                         |
                                         v
                    +--------------------+--------------------+
                    |                                         |
        bge-small-en-v1.5 (CPU)                       BM25 tokenizer
                    |                                         |
                    v                                         v
           FAISS IndexFlatIP                          Lucene BM25
                    |                                         |
                    +------------> RRF fusion <---------------+
                                         |
                                         v
                        Cross-Encoder Reranker (CPU)
                                         |
                                         v
                 Ollama /api/chat (Vision) or /api/generate
                                         |
                                         v
                          Answer + [filename, p. X]
```

## Quick Start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

`install.ps1` checks for `uv` and `Ollama` (offers to install missing tools via `winget`, refreshes the session `PATH`, or pass `-AutoInstall`), runs `uv sync --frozen`, asks for your PC tier (`1` Minimum / `2` Recommended / `3` Best), pulls the matching model, and saves `config/hardware_profile.json`. `run.ps1` checks Ollama (starts it in the background if stopped) and launches Streamlit. Pressing `Ctrl+C` in that window stops both Streamlit and Ollama (pass `-KeepOllama` to leave Ollama running).

The first time you index a PDF, `BAAI/bge-small-en-v1.5` (~130 MB) is downloaded once from Hugging Face and cached locally. The first time you ask a question with smart reranking enabled, `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB) is cached the same way. After that, indexing and search run offline. Scanned pages use table-aware local OCR; on Recommended and Best presets, Ollama Vision inspects up to 2 retrieved page images directly for graphs, diagrams, and tables.

## Quick Start (Linux / macOS)

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download). Make sure Ollama is running (`ollama serve`) before running `setup_wizard.py`.

```bash
uv sync --frozen
uv run python scripts/setup_wizard.py --skip-sync
uv run streamlit run app.py --server.address 127.0.0.1
```

| Tier | Target Hardware | Model | Vision | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | No (text-only) | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `gemma3:4b` | Yes | ~3.3 GB | `4096` | `5` |
| Best | 8 GB+ VRAM GPU | `qwen2.5vl:7b` | Yes | ~6.0 GB | `4096` | `6` |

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
uv run local-pdf-rag query "What does J = F * delta t = delta p represent?" --top-k 5 --rerank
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

Data is stored locally in `data/library/` (per-PDF chunk metadata and vectors), `data/files/` (local PDF copies used by Vision page reading), and `data/index/` (FAISS index and embedding model metadata).

Upgrading from `v1.x` to `v2.0.0`: delete `data\` (or run `uninstall.ps1` and pick option 1) and re-add your PDFs so vectors use `BAAI/bge-small-en-v1.5` and `data/files/` is populated for Vision.

## Smoke Benchmark

Run the evaluation harness yourself:

```powershell
uv run python eval/run_eval.py
```

Small smoke benchmark baseline (`v1.2.1`, before the `v2.0.0` `bge-small` + reranker + Vision upgrade) on 2 synthetic study PDFs (`physics_mechanics.pdf`, `intro_statistics.pdf`, 16 chunks, 20 Q&A pairs) recorded in `eval/results.json`. Because 16 chunks is small, treat this as a regression check rather than a large-corpus accuracy benchmark. Re-run `eval/run_eval.py` locally to measure `v2.0.0` models on your machine.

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

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

Built and tested with help from Google Antigravity.

## License

MIT (`lilbordyyy`).
