<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/hero-light.svg">
  <img src="docs/hero-dark.svg" width="880" alt="Local-PDF-RAG offline pipeline and sample cited answer">
</picture>

<p>
  <a href="https://github.com/lilbordyyy/Local-PDF-RAG/releases"><img src="https://img.shields.io/github/v/release/lilbordyyy/Local-PDF-RAG?style=flat&amp;label=Release&amp;labelColor=0D1117&amp;color=F5C451" alt="Latest release"></a>
  <a href="https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/lilbordyyy/Local-PDF-RAG/ci.yml?branch=main&amp;style=flat&amp;label=CI&amp;labelColor=0D1117&amp;color=30D158" alt="CI status"></a>
  <a href="https://github.com/lilbordyyy/Local-PDF-RAG/security/code-scanning"><img src="https://github.com/lilbordyyy/Local-PDF-RAG/actions/workflows/github-code-scanning/codeql/badge.svg" alt="CodeQL status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-FF453A?style=flat&amp;labelColor=0D1117" alt="License: MIT"></a>
</p>

<p><a href="#quick-start">Quick Start</a> · <a href="#highlights">Highlights</a> · <a href="#faq">FAQ</a> · <a href="https://github.com/lilbordyyy/Local-PDF-RAG/releases">Releases</a></p>

</div>

Ask questions about your local PDFs with no cloud APIs or API keys. Everything from indexing and hybrid search to Ollama chat runs on your machine, with exact `[filename, p. X]` citations.


## Highlights

Add your study PDFs once, then search and chat with them offline from the web UI, terminal, or an MCP client.

- **100% Local & Private:** Your PDFs stay on your machine. Indexing, search, and chat run through Ollama with no cloud calls or API keys.
- **Exact Page Citations:** Hybrid `BAAI/bge-small-en-v1.5` (`FAISS IndexIDMap2`), SQLite WAL/FTS5 BM25, and ONNX cross-encoder reranking point you to the exact page.
- **Tables, OCR & Vision:** `pymupdf4llm` reads Markdown tables, table-aware `RapidOCR` handles scanned pages, and Ollama Vision works on `4 GB+` presets (or any local Vision model you pick in Settings).
- **Persistent Study Workspace:** Save multi-session chat history, group PDFs into named collections, and export Markdown (`.md`) or offline HTML evidence reports (`.html`).
- **UI, CLI & MCP:** Use the Streamlit chat UI, the terminal CLI (`index`, `list`, `query`, `ask`, `chat`, `delete`), or the optional read-only stdio MCP server.

### Hardware Tiers

Pick the preset that fits your PC during setup.

| Tier | Target Hardware | Model | Vision | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | ![Vision: Text-only](https://img.shields.io/badge/Vision-Text--only-8B949E?style=flat&labelColor=0D1117) | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `gemma3:4b` | ![Vision: Included](https://img.shields.io/badge/Vision-Included-30D158?style=flat&labelColor=0D1117) | ~3.3 GB | `4096` | `5` |
| Best | 8 GB+ VRAM GPU | `qwen2.5vl:7b` | ![Vision: Included](https://img.shields.io/badge/Vision-Included-30D158?style=flat&labelColor=0D1117) | ~6.0 GB | `8192` | `6` |

## Quick Start

**Windows (Installer):**

Download `Local-PDF-RAG-vX.Y.Z-Setup.exe` from the [latest release](https://github.com/lilbordyyy/Local-PDF-RAG/releases/latest) and run it. It installs to `%LOCALAPPDATA%\Programs\Local-PDF-RAG` with no admin rights, adds Start Menu shortcuts, and launches first-time setup.

If Windows SmartScreen warns about an unrecognized publisher, click **More info** -> **Run anyway**.

**Windows (PowerShell / Source or ZIP):**

Clone the repo or extract the release ZIP, then open PowerShell inside `Local-PDF-RAG` and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

**Linux / macOS** (make sure [uv](https://docs.astral.sh/uv/) is installed and [Ollama](https://ollama.com/download) is running via `ollama serve`):

```bash
uv sync --frozen
uv run python scripts/setup_wizard.py --skip-sync
uv run streamlit run app.py --server.address 127.0.0.1
```

On Linux or macOS, clone the repository (or extract the ZIP) and open a terminal inside the folder:

```bash
git clone https://github.com/lilbordyyy/Local-PDF-RAG.git
cd Local-PDF-RAG
```

Install `uv` and Ollama first. Start Ollama (`ollama serve` in a separate terminal, or the Ollama app on macOS), then run the commands above. Open the URL Streamlit prints; the app binds to `127.0.0.1` only, so it is not reachable from other devices.

Common problems: `uv: command not found` means `uv` is not installed or the terminal needs reopening; a connection error to Ollama usually means `ollama serve` is not running; if port 8501 is busy, stop the other Streamlit app or append `--server.port 8502` to the run command.

> [!NOTE]
> First-time setup downloads ~150 MB of ONNX search models plus your chosen Ollama model. After that, everything works offline. If you downloaded a Release ZIP on Windows, right-click the ZIP, open **Properties**, and check **Unblock** before extracting.

## Guides

<a id="faq"></a>
<details>
<summary><strong>FAQ</strong></summary>

**What does Local-PDF-RAG do?**<br>
You add PDF files (notes, textbooks, reports) and ask questions in a local chat window. It answers using your PDFs and cites the exact file name and page number.

---

**Are my PDFs uploaded to the cloud or any AI company?**<br>
**No.** Everything runs on your own computer through Ollama, with no API keys or accounts.

---

**Does it need internet?**<br>
- First-time setup downloads ~150 MB of ONNX search models plus your chosen Ollama model.
- After setup, search and chat work offline.

---

**Do I need an expensive GPU or coding skills?**<br>
**No.** Run `install.ps1` once, pick your PC tier (even an 8 GB RAM laptop works on the Minimum preset), and launch the chat UI with `run.ps1`.

---

**How do I uninstall it?**<br>
If you used `Setup.exe`, uninstall from Windows **Settings -> Apps** (it also runs `uninstall.ps1` to clean up indexed data and cached models). For source or ZIP installs, run `uninstall.ps1` directly.

</details>

<details>
<summary><strong>Architecture &amp; Pipeline</strong></summary>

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
<summary><strong>Setup Notes, First-Run Cache &amp; Upgrading</strong></summary>

- `install.ps1` checks for `uv` and `Ollama` (offers `winget` install or `-AutoInstall`), runs `uv sync --frozen`, asks for your PC tier (`1` / `2` / `3`), pulls the matching model, and saves `config/hardware_profile.json`.
- `run.ps1` starts Ollama if stopped and launches Streamlit. Press `Ctrl+C` to stop Streamlit and any Ollama process started by `run.ps1`; pass `-KeepOllama` or `-StopAllOllama` to control shutdown.
- First-run ONNX caches: `BAAI/bge-small-en-v1.5` (~67 MB) and `Xenova/ms-marco-MiniLM-L-6-v2` (~80 MB) cache in `~/.cache/local-pdf-rag/fastembed` (override with `FASTEMBED_CACHE_PATH`).
- Storage: `data/index/library.db`, `data/index/faiss.index`, `data/files/`, `data/sessions/`, and `data/collections.json`. Existing `v2.0.x` `data/library/` stores auto-migrate on first open.

> [!TIP]
> **Upgrading:** From `v2.0.x` (PyTorch) to FastEmbed ONNX, your existing FAISS indexes keep working with no re-index needed (run `uninstall.ps1` to clear old PyTorch caches if you want the space back). From `v1.x`, delete `data\` (or run `uninstall.ps1` option 1) and re-add your PDFs.

</details>

<details>
<summary><strong>CLI Usage &amp; Sample Output</strong></summary>

```powershell
uv run local-pdf-rag index path\to\notes.pdf
uv run local-pdf-rag index path\to\folder --no-ocr
uv run local-pdf-rag index path\to\notes.pdf --force
uv run local-pdf-rag index path\to\notes.pdf --pages "1-15"
uv run local-pdf-rag list
uv run local-pdf-rag query "What does J = F * delta t = delta p represent?" --top-k 5 --rerank
uv run local-pdf-rag query "Ohms law" --mode semantic --source Physics_Ch4.pdf --json
uv run local-pdf-rag ask "What is linear momentum?" --top-k 5 --rerank
uv run local-pdf-rag ask "Summarize the table" --vision always --json
uv run local-pdf-rag ask "What is linear momentum?" --html-out report.html
uv run local-pdf-rag chat --model gemma3:4b
uv run local-pdf-rag delete Physics_Ch4.pdf
```

```text
1. [physics_mechanics.pdf, p. 3] (score: 0.0326)
   object equals its change in kinetic energy: W_net = delta KE. Average power is the rate of doing work, P = W / t, measured in watts (W).
2. [physics_mechanics.pdf, p. 4] (score: 0.0322)
   Chapter 4: Linear Momentum and Collisions Linear momentum is defined as the product of an objects mass and velocity: p = m * v. Its SI unit is kg m/s.
```

</details>

<details>
<summary><strong>Local MCP Server (Optional)</strong></summary>

Expose your indexed PDF library to local MCP clients over stdio with no network sockets:

```powershell
uv sync --extra mcp
uv run --no-sync local-pdf-rag mcp --data-dir ./data
```

Tools: `list_pdfs`, `search_pdfs`, `read_pdf_page` (supports `include_image: true`).

```json
{
  "mcpServers": {
    "local-pdf-rag": {
      "command": "uv",
      "args": ["--directory", "/path/to/Local-PDF-RAG", "run", "--no-sync", "local-pdf-rag", "mcp", "--data-dir", "/path/to/Local-PDF-RAG/data"]
    }
  }
}
```

</details>

<details>
<summary><strong>Smoke Benchmark</strong></summary>

Run locally: `uv run python eval/run_eval.py --skip-llm` (add `--rerank` for cross-encoder reranking).

| Retrieval Mode | Recall@1 | Recall@3 | Recall@5 | PyTorch CPU | FastEmbed ONNX CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Semantic Only (`BAAI/bge-small-en-v1.5`) | `90.00%` | `95.00%` | `100.00%` | `9.13 ms` | `3.91 ms` |
| Hybrid (SQLite FTS5 BM25 + FAISS RRF) | `85.00%` | `95.00%` | `100.00%` | `9.33 ms` | `5.50 ms` |
| Semantic + Cross-Encoder Rerank | `95.00%` | `95.00%` | `95.00%` | `76.53 ms` | `55.66 ms` |
| Hybrid + Cross-Encoder Rerank | `95.00%` | `95.00%` | `95.00%` | `76.60 ms` | `54.99 ms` |

| Metric | PyTorch CPU | FastEmbed ONNX CPU |
| :--- | :--- | :--- |
| `.venv` disk size | `1,549.7 MB` | `733.0 MB` (`-52.7%`) |
| Cold import (median) | `5,139 ms` | `539 ms` (`9.5x` faster) |
| Cold first embed (median) | `5,292 ms` | `709 ms` (`7.5x` faster) |

Baseline generation (`qwen2.5:3b`, Hybrid): `100.00%` (20/20) citation accuracy, `2,623.63 ms` avg latency, `0` errors.

</details>

<details>
<summary><strong>Tests, Linting &amp; Uninstall</strong></summary>

```powershell
uv run ruff check .
uv run pytest -v
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
```

</details>

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and browse [open good first issues](https://github.com/lilbordyyy/Local-PDF-RAG/issues?q=is%3Aopen+label%3A%22good+first+issue%22):

- **Move Linux/macOS troubleshooting tips into FAQ** ([#111](https://github.com/lilbordyyy/Local-PDF-RAG/issues/111)) — `good first issue`
- **Add offline tests for empty and unreadable PDFs** ([#112](https://github.com/lilbordyyy/Local-PDF-RAG/issues/112)) — `good first issue`
- **Retrieval & citation benchmarks** — test new PDF layouts or OCR edge cases using `eval/run_eval.py --skip-llm`
- **Bug fixes & docs** — report broken Windows/Linux/macOS setup steps or tighten unclear FAQ answers

---

<div align="center">

**Built by [lilbordyyy](https://github.com/lilbordyyy)** · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Support via Finance HQ](https://lilbordyyy.github.io/Finance-HQ/)

<sub>Built and tested with help from Google Antigravity.</sub>

</div>
