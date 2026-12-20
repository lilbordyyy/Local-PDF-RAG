# local-pdf-rag

A local, offline PDF question-answering tool with exact `[filename, p. X]` page citations. No cloud APIs or API keys required.

## Status

Version `1.0.0`: PDF extraction, CPU embeddings (`all-MiniLM-L6-v2`), persistent FAISS index, hybrid BM25 + FAISS retrieval (Reciprocal Rank Fusion), 3-tier hardware presets, Windows setup script, Streamlit web UI, CLI, and offline tests.

## Architecture

```text
PDF files --> pypdf (page text) --> chunker (450 chars, 60 overlap)
                                         |
                                         v
                    +--------------------+--------------------+
                    |                                         |
         all-MiniLM-L6-v2 (CPU)                      BM25 tokenizer
                    |                                         |
                    v                                         v
           FAISS IndexFlatIP                           BM25Okapi
                    |                                         |
                    +------------> RRF fusion <---------------+
                                         |
                                         v
                           Ollama (localhost:11434)
                                         |
                                         v
                           Answer + [filename, p. X]
```

## Quick Start (Windows)

Requires [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download).

```powershell
.\install.ps1
uv run streamlit run app.py
```

`install.ps1` checks `uv` and `ollama`, asks for your PC tier (`1` Minimum / `2` Recommended / `3` Best), installs Python dependencies, pulls the matching model, and saves `config/hardware_profile.json`.

| Tier | Target Hardware | Model | Approx. Memory | `num_ctx` | `top_k` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Minimum | 2 GB VRAM GPU or 8 GB RAM (CPU-only) | `qwen2.5:1.5b` | ~1.1 GB | `2048` | `3` |
| Recommended | 4 GB VRAM GPU | `qwen2.5:3b` | ~2.1 GB | `3072` | `4` |
| Best | 8 GB+ VRAM GPU | `qwen2.5:7b` | ~4.7 GB | `4096` | `5` |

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

Search indexed PDFs (`--mode hybrid` is default; pass `--mode semantic` for vector-only search):

```powershell
uv run local-pdf-rag query "What does J = F * delta t = delta p represent?" --top-k 5
uv run local-pdf-rag query "Ohms law" --mode semantic --source Physics_Ch4.pdf
```

Delete a PDF from the library:

```powershell
uv run local-pdf-rag delete Physics_Ch4.pdf
```

Data is stored locally in `data/library/` (per-PDF chunk metadata and vectors) and `data/index/` (FAISS index).

## Benchmarks

Run the evaluation harness yourself:

```powershell
uv run python eval/run_eval.py
```

Verified results on 2 synthetic study PDFs (`physics_mechanics.pdf`, `intro_statistics.pdf`, 16 chunks, 20 Q&A pairs including exact-term and formula queries) recorded in `eval/results.json`:

| Retrieval Mode | Recall@3 | Recall@5 | Avg CPU Latency |
| :--- | :--- | :--- | :--- |
| Semantic Only (FAISS, `all-MiniLM-L6-v2`) | `100.00%` | `100.00%` | `5.64 ms` |
| Hybrid (BM25 + FAISS RRF) | `100.00%` | `100.00%` | `5.74 ms` |

| Generation Model | Citation Accuracy | Avg Latency | Notes |
| :--- | :--- | :--- | :--- |
| `qwen2.5:1.5b` | Pending | Pending | Ollama not running on benchmark PC |
| `qwen2.5:3b` | Pending | Pending | Ollama not running on benchmark PC |

Hybrid retrieval adds roughly `0.10 ms` per query on this corpus while preserving exact symbol and formula matching alongside semantic search. On larger corpora with overlapping terminology, hybrid RRF prevents exact identifiers from being buried by general paraphrases.

## Tests and Linting

Unit tests run offline using generated PDFs, a deterministic fake embedder, and mocked Ollama HTTP responses:

```powershell
uv run ruff check .
uv run pytest -v
```

## License

MIT (`lilbordyyy`).
