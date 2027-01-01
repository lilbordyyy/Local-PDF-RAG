"""Offline unit tests for evaluation metrics and harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.ingest import Chunk
from local_pdf_rag.store import SearchResult

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from run_eval import citation_matches, hit_at_k, run_evaluation  # noqa: E402


def test_hit_at_k_checks_source_and_page() -> None:
    results = [
        SearchResult(chunk=Chunk("a::p1::c0", "a.pdf", 1, "first"), score=0.9),
        SearchResult(chunk=Chunk("b::p2::c0", "b.pdf", 2, "second"), score=0.8),
        SearchResult(chunk=Chunk("a::p3::c0", "a.pdf", 3, "third"), score=0.7),
        SearchResult(chunk=Chunk("a::p4::c0", "a.pdf", 4, "fourth"), score=0.6),
    ]
    assert hit_at_k(results, "a.pdf", 3, k=3) is True
    assert hit_at_k(results, "a.pdf", 4, k=3) is False
    assert hit_at_k(results, "a.pdf", 4, k=5) is True


def test_citation_matches_exact_source_and_page() -> None:
    answer = "Kinetic energy equals 0.5 * m * v^2 [physics_mechanics.pdf, p. 3]."
    assert citation_matches(answer, "physics_mechanics.pdf", 3) is True
    assert citation_matches(answer, "physics_mechanics.pdf", 2) is False
    assert citation_matches(answer, "intro_statistics.pdf", 3) is False


def test_run_evaluation_offline_with_fake_embedder(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    make_pdf(docs_dir / "physics.pdf", ["Force equals mass times acceleration."])
    make_pdf(docs_dir / "stats.pdf", ["Median resists strong outliers."])

    dataset_path = tmp_path / "qa.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "mass times acceleration",
                    "expected_answer": "Force",
                    "source": "physics.pdf",
                    "page": 1,
                },
                {
                    "id": "q2",
                    "question": "strong outliers",
                    "expected_answer": "Median",
                    "source": "stats.pdf",
                    "page": 1,
                },
            ]
        ),
        encoding="utf-8",
    )

    report = run_evaluation(
        docs_dir=docs_dir,
        dataset_path=dataset_path,
        embedder=FakeEmbedder(),
        skip_llm=True,
    )
    assert report["docs_count"] == 2
    assert report["retrieval"]["num_questions"] == 2
    for mode in ("semantic", "hybrid"):
        assert report["retrieval"][mode]["recall_at_3"] == 1.0
        assert report["retrieval"][mode]["recall_at_5"] == 1.0
        assert report["retrieval"][mode]["avg_latency_ms"] >= 0.0
    assert report["generation"] == []


def test_run_evaluation_reranks_retrieval_when_requested(tmp_path: Path) -> None:
    import run_eval

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    make_pdf(docs_dir / "physics.pdf", ["Force equals mass times acceleration."])
    make_pdf(docs_dir / "statistics.pdf", ["Median is robust against strong outliers."])
    dataset_path = tmp_path / "qa.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "mass times acceleration",
                    "expected_answer": "Force",
                    "source": "physics.pdf",
                    "page": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    rerank_calls: list[tuple[str, int]] = []

    class FakeReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            rerank_calls.append((query, len(texts)))
            return [1.0] * len(texts)

    with patch.object(run_eval, "CrossEncoderReranker", FakeReranker):
        report = run_eval.run_evaluation(
            docs_dir=docs_dir,
            dataset_path=dataset_path,
            embedder=FakeEmbedder(),
            skip_llm=True,
            rerank=True,
        )

    assert rerank_calls
    assert report["retrieval"]["rerank"] is True


def test_run_evaluation_rejects_empty_corpus(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    dataset_path = tmp_path / "qa.json"
    dataset_path.write_text("[]", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="No PDF files found"):
        run_evaluation(
            docs_dir=docs_dir,
            dataset_path=dataset_path,
            embedder=FakeEmbedder(),
            skip_llm=True,
        )


def test_run_evaluation_rejects_malformed_query_json(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    make_pdf(docs_dir / "physics.pdf", ["Force equals mass times acceleration."])
    dataset_path = tmp_path / "qa.json"
    dataset_path.write_text("[{not valid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        run_evaluation(
            docs_dir=docs_dir,
            dataset_path=dataset_path,
            embedder=FakeEmbedder(),
            skip_llm=True,
        )


def test_main_fails_without_writing_output_on_empty_corpus(tmp_path: Path) -> None:
    import run_eval

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    dataset_path = tmp_path / "qa.json"
    dataset_path.write_text("[]", encoding="utf-8")
    output_path = tmp_path / "results.json"

    with pytest.raises(FileNotFoundError, match="No PDF files found"):
        run_eval.main(
            [
                "--docs-dir",
                str(docs_dir),
                "--dataset",
                str(dataset_path),
                "--output",
                str(output_path),
                "--skip-llm",
            ]
        )
    assert not output_path.exists()
