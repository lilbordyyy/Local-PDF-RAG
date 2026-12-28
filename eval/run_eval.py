"""Evaluation harness for retrieval recall, CPU latency, and citation accuracy."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from local_pdf_rag.config import DEFAULT_OLLAMA_URL, load_profiles
from local_pdf_rag.ingest import list_pdf_files
from local_pdf_rag.llm import OllamaClient, OllamaError, extract_citations, normalize_citation
from local_pdf_rag.retriever import CrossEncoderReranker, HybridRetriever, RetrievalMode
from local_pdf_rag.store import Embedder, SearchResult, VectorStore

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = EVAL_DIR / "sample_docs"
DEFAULT_DATASET_PATH = EVAL_DIR / "qa_dataset.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "results.json"


def hit_at_k(results: list[SearchResult], source: str, page: int, k: int) -> bool:
    """Return True if (source, page) appears in the top-k retrieved results."""
    return any(
        item.chunk.source == source and item.chunk.page == page
        for item in results[:k]
    )


def citation_matches(answer_text: str, expected_source: str, expected_page: int) -> bool:
    """Return True if inline citations include the exact expected source and page."""
    target = normalize_citation(f"{expected_source}, p. {expected_page}").lower()
    for citation in extract_citations(answer_text):
        if normalize_citation(citation).lower() == target:
            return True
    return False


def evaluate_retrieval(
    store: VectorStore,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode = "semantic",
    rerank: bool = False,
) -> dict[str, Any]:
    """Compute Recall@1, Recall@3, Recall@5, and average CPU retrieval latency (ms)."""
    if not dataset:
        return {
            "mode": mode,
            "num_questions": 0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "avg_latency_ms": 0.0,
            "per_question": [],
        }

    retriever = HybridRetriever(store, reranker=CrossEncoderReranker() if rerank else None)
    # Warm up the embedder (and BM25 cache in hybrid mode) once.
    _ = retriever.retrieve(
        dataset[0]["question"], top_k=5, mode=mode, use_reranker=rerank
    )

    hits_1 = 0
    hits_3 = 0
    hits_5 = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for row in dataset:
        question = str(row["question"])
        expected_source = str(row["source"])
        expected_page = int(row["page"])

        start = time.perf_counter()
        results = retriever.retrieve(question, top_k=5, mode=mode, use_reranker=rerank)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        h1 = hit_at_k(results, expected_source, expected_page, k=1)
        h3 = hit_at_k(results, expected_source, expected_page, k=3)
        h5 = hit_at_k(results, expected_source, expected_page, k=5)
        hits_1 += int(h1)
        hits_3 += int(h3)
        hits_5 += int(h5)

        details.append(
            {
                "id": row.get("id", ""),
                "source": expected_source,
                "page": expected_page,
                "hit_at_1": h1,
                "hit_at_3": h3,
                "hit_at_5": h5,
                "latency_ms": round(elapsed_ms, 2),
                "top_result": (
                    f"{results[0].chunk.source}, p. {results[0].chunk.page}"
                    if results
                    else None
                ),
            }
        )

    total = len(dataset)
    return {
        "mode": mode,
        "num_questions": total,
        "recall_at_1": round(hits_1 / total, 4),
        "recall_at_3": round(hits_3 / total, 4),
        "recall_at_5": round(hits_5 / total, 4),
        "avg_latency_ms": round(sum(latencies_ms) / total, 2),
        "per_question": details,
    }


def evaluate_generation(
    store: VectorStore,
    dataset: list[dict[str, Any]],
    client: OllamaClient,
    model: str,
    num_ctx: int = 3072,
    top_k: int = 4,
    mode: RetrievalMode = "hybrid",
    rerank: bool = False,
) -> dict[str, Any]:
    """Measure Citation Accuracy and average generation latency for a local Ollama model."""
    if not dataset:
        return {
            "model": model,
            "mode": mode,
            "status": "skipped",
            "citation_accuracy": None,
            "avg_latency_ms": None,
            "num_questions": 0,
        }

    reranker = CrossEncoderReranker() if rerank else None
    retriever = HybridRetriever(store, reranker=reranker)
    correct = 0
    latencies_ms: list[float] = []
    errors = 0

    for row in dataset:
        question = str(row["question"])
        expected_source = str(row["source"])
        expected_page = int(row["page"])
        target = normalize_citation(f"{expected_source}, p. {expected_page}").lower()
        results = retriever.retrieve(question, top_k=top_k, mode=mode, use_reranker=rerank)

        start = time.perf_counter()
        try:
            answer = client.answer(
                question=question,
                results=results,
                model=model,
                num_ctx=num_ctx,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)
            if answer.found and any(
                normalize_citation(c).lower() == target for c in answer.citations
            ):
                correct += 1
        except OllamaError:
            errors += 1

    total = len(dataset)
    avg_latency = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else None
    return {
        "model": model,
        "mode": mode,
        "status": "ok" if errors == 0 else "partial_errors",
        "num_questions": total,
        "errors": errors,
        "citation_accuracy": round(correct / total, 4),
        "avg_latency_ms": avg_latency,
    }


def run_evaluation(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    embedder: Embedder | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    models: list[str] | None = None,
    skip_llm: bool = False,
    rerank: bool = False,
) -> dict[str, Any]:
    """Run full retrieval evaluation and optional Ollama model evaluation."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    profiles = load_profiles()

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = VectorStore(data_dir=Path(tmp_dir), embedder=embedder)
        pdf_files = list_pdf_files(docs_dir)
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {docs_dir}")

        index_start = time.perf_counter()
        total_chunks = sum(store.add_pdf(pdf_file) for pdf_file in pdf_files)
        index_time_ms = round((time.perf_counter() - index_start) * 1000.0, 2)

        semantic_metrics = evaluate_retrieval(store, dataset, mode="semantic", rerank=rerank)
        hybrid_metrics = evaluate_retrieval(store, dataset, mode="hybrid", rerank=rerank)

        generation_results: list[dict[str, Any]] = []
        ollama_available = False
        if not skip_llm:
            client = OllamaClient(base_url=ollama_url)
            status = client.check_status()
            ollama_available = status.running
            target_models = models or [
                profiles["minimum"].model,
                profiles["recommended"].model,
            ]
            if status.running:
                for model in target_models:
                    if client.has_model(model, status=status):
                        matched_profile = next(
                            (p for p in profiles.values() if p.model == model),
                            profiles["recommended"],
                        )
                        generation_results.append(
                            evaluate_generation(
                                store=store,
                                dataset=dataset,
                                client=client,
                                model=model,
                                num_ctx=matched_profile.num_ctx,
                                top_k=matched_profile.top_k,
                                rerank=rerank,
                            )
                        )
                    else:
                        generation_results.append(
                            {
                                "model": model,
                                "status": "pending_model_not_pulled",
                                "citation_accuracy": None,
                                "avg_latency_ms": None,
                            }
                        )
            else:
                for model in target_models:
                    generation_results.append(
                        {
                            "model": model,
                            "status": "pending_ollama_not_running",
                            "citation_accuracy": None,
                            "avg_latency_ms": None,
                        }
                    )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "docs_count": len(pdf_files),
        "chunks_count": total_chunks,
        "index_time_ms": index_time_ms,
        "retrieval": {
            "embedding_model": getattr(store.embedder, "model_name", "custom"),
            "device": "cpu",
            "rerank": rerank,
            "num_questions": semantic_metrics["num_questions"],
            "semantic": {
                "recall_at_1": semantic_metrics["recall_at_1"],
                "recall_at_3": semantic_metrics["recall_at_3"],
                "recall_at_5": semantic_metrics["recall_at_5"],
                "avg_latency_ms": semantic_metrics["avg_latency_ms"],
            },
            "hybrid": {
                "recall_at_1": hybrid_metrics["recall_at_1"],
                "recall_at_3": hybrid_metrics["recall_at_3"],
                "recall_at_5": hybrid_metrics["recall_at_5"],
                "avg_latency_ms": hybrid_metrics["avg_latency_ms"],
            },
        },
        "ollama_available": ollama_available,
        "generation": generation_results,
        "details": {
            "semantic": semantic_metrics["per_question"],
            "hybrid": hybrid_metrics["per_question"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local-pdf-rag evaluation benchmark.")
    parser.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--output", default=str(DEFAULT_RESULTS_PATH))
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args(argv)

    report = run_evaluation(
        docs_dir=Path(args.docs_dir),
        dataset_path=Path(args.dataset),
        ollama_url=args.ollama_url,
        models=args.models,
        skip_llm=args.skip_llm,
        rerank=args.rerank,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    r = report["retrieval"]
    sem = r["semantic"]
    hyb = r["hybrid"]
    print(f"Indexed {report['docs_count']} PDF(s), {report['chunks_count']} chunk(s).")
    print(
        f"Semantic Only | Recall@1: {sem['recall_at_1']:.2%} | "
        f"Recall@3: {sem['recall_at_3']:.2%} | "
        f"Recall@5: {sem['recall_at_5']:.2%} | "
        f"Avg CPU Latency: {sem['avg_latency_ms']:.2f} ms"
    )
    print(
        f"Hybrid (RRF)  | Recall@1: {hyb['recall_at_1']:.2%} | "
        f"Recall@3: {hyb['recall_at_3']:.2%} | "
        f"Recall@5: {hyb['recall_at_5']:.2%} | "
        f"Avg CPU Latency: {hyb['avg_latency_ms']:.2f} ms"
    )
    for gen in report["generation"]:
        print(f"Generation [{gen['model']}]: {gen['status']}")
    print(f"Saved results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
