<div align="center">

# Local-PDF-RAG

<p><strong>Ask questions about your PDFs offline, with exact page citations.</strong></p>

[![CI](https://img.shields.io/github/actions/workflow/status/lilbordyyy/Local-PDF-RAG/ci.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=E6EDF3&labelColor=0D1117)](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/lilbordyyy/Local-PDF-RAG/github-code-scanning/codeql?style=flat-square&label=CodeQL&logo=github&logoColor=E6EDF3&labelColor=0D1117)](https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/github-code-scanning/codeql)
[![Release](https://img.shields.io/github/v/release/lilbordyyy/Local-PDF-RAG?style=flat-square&label=Release&logo=github&logoColor=E6EDF3&labelColor=0D1117&color=1F6FEB)](https://github.com/lilbordyyy/Local-PDF-RAG/releases)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-8957E5?style=flat-square&logo=python&logoColor=E6EDF3&labelColor=0D1117)](https://github.com/lilbordyyy/Local-PDF-RAG#quick-start)
[![Offline](https://img.shields.io/badge/Offline-100%25-238636?style=flat-square&labelColor=0D1117)](#faq)
[![License](https://img.shields.io/badge/License-MIT-30363D?style=flat-square&labelColor=0D1117)](LICENSE)

<p><a href="#quick-start">Quick Start</a> · <a href="#faq">FAQ</a> · <a href="#guides">Guides</a> · <a href="https://github.com/lilbordyyy/Local-PDF-RAG/releases">Releases</a></p>

<img src="docs/hero-preview.svg" width="860" alt="Local-PDF-RAG offline pipeline and sample cited answer">

</div>

## Highlights

- **100% Local & Private:** No cloud APIs or API keys. Indexing, search, and chat run on your machine through Ollama.
- **Exact Page Citations:** Every answer links back to `[filename, p. X]` using hybrid `BAAI/bge-small-en-v1.5` (`FAISS IndexIDMap2`), SQLite WAL/FTS5 BM25, and an ONNX cross-encoder reranker.
- **Tables, OCR & Vision:** Reads Markdown tables with `pymupdf4llm`, handles scanned pages via table-aware `RapidOCR`, and inspects diagrams/graphs with Ollama Vision on `4 GB+` presets (or any locally installed Vision model picked in Settings).
- **Dynamic Ollama Models & CLI Q&A:** Pick any locally pulled Ollama model with automatic `/api/show` Vision/reasoning detection, and run grounded `ask` or interactive `chat` sessions right from the terminal.
- **Persistent Study Workspace:** Saves multi-session chat history locally, groups PDFs into named collections for one-click retrieval filtering, and exports cited Q&A sessions to Markdown (`.md`) or interactive offline HTML evidence reports (`.html`) with highlighted quote spans.
- **Cross-Platform UI, CLI & MCP:** Runs on Windows, Linux, and macOS with a Streamlit chat UI, terminal CLI, and optional local MCP server.

## Quick Start

**Windows (PowerShell):**

Run `git clone https://github.com/lilbordyyy/Local-PDF-RAG.git`, then open PowerShell in `Local-PDF-RAG` (or extract the downloaded ZIP and open PowerShell in that folder).

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

**Linux / macOS** (requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download) running via `ollama serve`):

```bash
uv sync --frozen
uv run python scripts/setup_wizard.py --skip-sync
uv run streamlit run app.py --server.address 127.0.0.1
```

| Tier | Target Hardware | Model | Vision | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | No (text-only) | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `gemma3:4b` | Yes | ~3.3 GB | `4096` | `5` |
| Best | 8 GB+ VRAM GPU | `qwen2.5vl:7b` | Yes | ~6.0 GB | `8192` | `6` |

## Guides

<a id="faq"></a>
<details>
<summary><strong>FAQ</strong></summary>

**What does Local-PDF-RAG do?**
You add PDF files (notes, textbooks, reports) and ask questions in a local chat window. It answers using your PDFs and cites the exact file name and page number.

**Are my PDFs uploaded to the cloud or any AI company?**
No. Everything runs on your own computer through Ollama, with no API keys or accounts.

**Does it need internet?**
Only during first-time setup to download the AI models (~150 MB of ONNX search models plus your chosen Ollama model). After that, it works offline.

**Do I need an expensive GPU or coding skills?**
No. Run `install.ps1` once, pick your PC tier (even an 8 GB RAM laptop works on the Minimum preset), and launch the chat UI with `run.ps1`.

**How do I uninstall it?**
Run `uninstall.ps1` to remove indexed data, cached models, or the whole setup cleanly.

</details>

<details>
<summary><strong>Architecture & Pipeline</strong></summary>

```mermaid
flowchart LR
  PDF["PDF files"] --> Parse["pymupdf4llm (Markdown + tables)"]
  Parse -->|sparse page| OCR["RapidOCR (table-aware)"]
  Parse --> Chunk["Chunker (900 chars, 120 overlap)"]
  OCR --> Chunk
  Chunk --> Emb["bge-small-en-v1.5 (ONNX CPU) → FAISS IndexIDMap2"]
  Chunk --> BM25["Formula tokenizer → SQLite WAL + FTS5 BM25"]
  Emb --> RRF["RRF fusion"]
  BM25 --> RRF
  RRF --> Rerank["Cross-Encoder Reranker (ONNX CPU)"]
  Rerank --> Ollama["Ollama /api/chat (Vision) or /api/generate"]
  Ollama --> Out["Answer + [filename, p. X]"]
```

</details>

<details>
<summary><strong>Setup Notes, First-Run Cache & Upgrading</strong></summary>

- `install.ps1` checks for `uv` and `Ollama` (offers to install missing tools via `winget`, refreshes the session `PATH`, or pass `-AutoInstall`), runs `uv sync --frozen`, asks for your PC tier (`1` Minimum / `2` Recommended / `3` Best), pulls the matching model, and saves `config/hardware_profile.json`.
- `run.ps1` checks Ollama (starts it in the background if stopped) and launches Streamlit. Pressing `Ctrl+C` stops Streamlit and any Ollama process started by `run.ps1`; pass `-KeepOllama` to keep that process running, or `-StopAllOllama` to stop all Ollama processes.
- The first time you index a PDF, `BAAI/bge-small-en-v1.5` (~67 MB ONNX) is downloaded once and cached in `~/.cache/local-pdf-rag/fastembed` (override with `FASTEMBED_CACHE_PATH`). The first time you ask a question with smart reranking enabled, `Xenova/ms-marco-MiniLM-L-6-v2` (~80 MB ONNX) is cached in the same folder. FastEmbed loads cached models with `local_files_only=True` first and falls back to download only on a cache miss, so indexing and search run offline after setup.
- On Recommended and Best presets, Ollama Vision inspects up to 2 retrieved page images directly for graphs, diagrams, and tables.
- Data is stored locally in `data/index/library.db` (SQLite WAL documents, chunks, embeddings, and FTS5 BM25 index), `data/index/faiss.index` (`FAISS IndexIDMap2` keyed by SQLite chunk ID), `data/files/` (local PDF copies used by Vision page reading and citation previews), `data/sessions/` (saved chat sessions without raw image bytes), and `data/collections.json` (named PDF collections). Existing `v2.0.x` `data/library/` stores auto-migrate on first open.
- **Upgrading from `v2.0.x` (PyTorch) to FastEmbed ONNX:** existing `v2.0.x` FAISS indexes built with `BAAI/bge-small-en-v1.5` remain compatible (no re-index required). Run `uninstall.ps1` if you want to remove the old Hugging Face PyTorch cache.
- **Upgrading from `v1.x`:** delete `data\` (or run `uninstall.ps1` and pick option 1) and re-add your PDFs so vectors use `BAAI/bge-small-en-v1.5` and `data/files/` is populated for Vision.

</details>

<details>
<summary><strong>CLI Usage & Sample Output</strong></summary>

Index a single PDF or a folder of PDFs (per-page OCR runs automatically on scanned pages; unchanged files are skipped automatically via SHA-256 unless `--force` is passed; pass `--no-ocr` to skip OCR):

```powershell
uv run local-pdf-rag index path\to\notes.pdf
uv run local-pdf-rag index path\to\folder --no-ocr
uv run local-pdf-rag index path\to\notes.pdf --force
uv run local-pdf-rag index path\to\notes.pdf --pages "1-15"
```

List indexed PDFs:

```powershell
uv run local-pdf-rag list
```

Search indexed PDFs (`--mode hybrid` is default; pass `--mode semantic` for vector-only search or `--json` for scripts):

```powershell
uv run local-pdf-rag query "What does J = F * delta t = delta p represent?" --top-k 5 --rerank
uv run local-pdf-rag query "Ohms law" --mode semantic --source Physics_Ch4.pdf --json
```

Ask a grounded question with live streaming and verified citations, or start an interactive multi-turn chat:

```powershell
uv run local-pdf-rag ask "What is linear momentum?" --top-k 5 --rerank
uv run local-pdf-rag ask "Summarize the table" --vision always --json
uv run local-pdf-rag ask "What is linear momentum?" --html-out report.html
uv run local-pdf-rag chat --model gemma3:4b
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

</details>

<details>
<summary><strong>Local MCP Server (Optional)</strong></summary>

Expose your indexed PDF library to local MCP clients (Claude Desktop, Cursor, VS Code, or Antigravity) over stdio with no network sockets.

Install the optional `mcp` extra:

```powershell
uv sync --extra mcp
```

Run the read-only stdio server against your library folder:

```powershell
uv run --no-sync local-pdf-rag mcp --data-dir ./data
```

Available read-only tools:

- `list_pdfs` — list indexed PDFs with page and chunk counts.
- `search_pdfs` — run hybrid (BM25 + FAISS) or semantic search with optional reranking and `[filename, p. X]` citations.
- `read_pdf_page` — read extracted text for a 1-indexed PDF page and optionally attach a rendered PNG image (`include_image: true`) for diagrams and tables.

Sample MCP client configuration:

```json
{
  "mcpServers": {
    "local-pdf-rag": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/Local-PDF-RAG",
        "run",
        "--no-sync",
        "local-pdf-rag",
        "mcp",
        "--data-dir",
        "/path/to/Local-PDF-RAG/data"
      ]
    }
  }
}
```

</details>

<details>
<summary><strong>Smoke Benchmark</strong></summary>

Run the evaluation harness yourself:

```powershell
uv run python eval/run_eval.py --skip-llm
uv run python eval/run_eval.py --skip-llm --rerank
```

CPU retrieval smoke benchmark on the 2 bundled study PDFs (`physics_mechanics.pdf`, `intro_statistics.pdf`, 20 Q&A pairs) comparing FastEmbed ONNX (`BAAI/bge-small-en-v1.5` + `Xenova/ms-marco-MiniLM-L-6-v2`) against the previous CPU PyTorch (`sentence-transformers`) stack on Windows. Treat this small corpus as a regression check rather than a large-corpus accuracy benchmark.

| Retrieval Mode | Recall@1 | Recall@3 | Recall@5 | PyTorch CPU | FastEmbed ONNX CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Semantic Only (`BAAI/bge-small-en-v1.5`) | `90.00%` | `95.00%` | `100.00%` | `9.13 ms` | `3.91 ms` |
| Hybrid (SQLite FTS5 BM25 + FAISS RRF) | `85.00%` | `95.00%` | `100.00%` | `9.33 ms` | `5.50 ms` |
| Semantic + Cross-Encoder Rerank | `95.00%` | `95.00%` | `95.00%` | `76.53 ms` | `55.66 ms` |
| Hybrid + Cross-Encoder Rerank | `95.00%` | `95.00%` | `95.00%` | `76.60 ms` | `54.99 ms` |

Footprint and cold-start comparison on the same machine:

| Metric | PyTorch CPU | FastEmbed ONNX CPU |
| :--- | :--- | :--- |
| `.venv` disk size | `1,549.7 MB` | `733.0 MB` (`-52.7%`) |
| Cold import (median) | `5,139 ms` | `539 ms` (`9.5x` faster) |
| Cold first embed (median) | `5,292 ms` | `709 ms` (`7.5x` faster) |

| Generation Model (`eval/results.json` baseline) | Retrieval Mode | Citation Accuracy | Avg Latency | Errors |
| :--- | :--- | :--- | :--- | :--- |
| `qwen2.5:3b` (Recommended, 4 GB preset) | Hybrid | `100.00%` (20/20) | `2,623.63 ms` | `0` |

Hybrid retrieval runs in roughly `5 ms` per query on CPU while keeping exact symbol, Unicode/Greek, and formula matching alongside semantic search.

</details>

<details>
<summary><strong>Tests, Linting & Uninstall</strong></summary>

Unit tests run offline using generated PDFs, a deterministic fake embedder, and mocked Ollama HTTP responses:

```powershell
uv run ruff check .
uv run pytest -v
```

On Windows, run the interactive uninstaller to choose what to remove (indexed PDFs, `.venv`, cached models, or Ollama). All prompts default to No:

```powershell
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
```

</details>

---

<div align="center">

**Built by [lilbordyyy](https://github.com/lilbordyyy)** · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Support via Finance HQ](https://lilbordyyy.github.io/Finance-HQ/)

<sub>Built and tested with help from Google Antigravity.</sub>

</div>
