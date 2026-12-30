"""Offline unit tests for hybrid BM25 + FAISS retrieval (RRF)."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.retriever import HybridRetriever, tokenize
from local_pdf_rag.store import VectorStore


def test_tokenize_preserves_formulas_and_subparts() -> None:
    tokens = tokenize("Use W_net = delta KE, Δx, σ, Ω, and v^2 = u^2 + 2*a*s with n-1.")
    assert "w_net" in tokens
    assert "net" in tokens
    assert "v^2" in tokens
    assert "n-1" in tokens
    assert "σ" in tokens or "ω" in tokens


def test_hybrid_retriever_validation(tmp_path: Path) -> None:
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        HybridRetriever(store, rrf_k=0)

    retriever = HybridRetriever(store)
    with pytest.raises(ValueError):
        retriever.retrieve("force", mode="invalid")  # type: ignore[arg-type]


def test_single_chunk_bm25_plus_and_empty_sources(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "single.pdf", ["Thermodynamics studies entropy and heat."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf)
    retriever = HybridRetriever(store)

    hits = retriever.retrieve("entropy", top_k=3, mode="hybrid")
    assert len(hits) == 1
    assert hits[0].chunk.source == "single.pdf"
    assert retriever.retrieve("entropy", top_k=3, mode="hybrid", sources=[]) == []


def test_semantic_mode_matches_store_search(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "physics.pdf",
        ["Force equals mass times acceleration.", "Momentum is mass times velocity."],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf)
    retriever = HybridRetriever(store)

    direct = store.search("momentum velocity", top_k=2)
    via_retriever = retriever.retrieve("momentum velocity", top_k=2, mode="semantic")
    assert via_retriever == direct


def test_hybrid_mode_boosts_exact_formula_and_filters_sources(tmp_path: Path) -> None:
    physics = make_pdf(
        tmp_path / "physics.pdf",
        [
            "General overview of forces and motion in mechanics.",
            "The work-energy theorem is written as W_net = delta KE.",
        ],
    )
    stats = make_pdf(
        tmp_path / "stats.pdf",
        ["Variance divides squared deviations by n-1 using Bessels correction."],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(physics)
    store.add_pdf(stats)
    retriever = HybridRetriever(store)

    results = retriever.retrieve("W_net", top_k=3, mode="hybrid")
    assert results
    assert results[0].chunk.source == "physics.pdf"
    assert results[0].chunk.page == 2

    only_stats = retriever.retrieve("n-1 Bessels", top_k=3, mode="hybrid", sources=["stats.pdf"])
    assert len(only_stats) == 1
    assert only_stats[0].chunk.source == "stats.pdf"


def test_bm25_cache_invalidates_on_add_and_delete(tmp_path: Path) -> None:
    first = make_pdf(tmp_path / "first.pdf", ["Alpha waves occur in calm states."])
    second = make_pdf(tmp_path / "second.pdf", ["Zeta constant equals forty two."])

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    retriever = HybridRetriever(store)

    store.add_pdf(first)
    # Zero-match BM25 exclusion: Lucene BM25 returns [] when query token is absent.
    assert retriever._bm25_rank("Zeta", allowed_sources=None, limit=2) == []

    store.add_pdf(second)
    assert retriever.retrieve("Zeta", top_k=2, mode="hybrid")[0].chunk.source == "second.pdf"

    store.delete_pdf("second.pdf")
    assert retriever._bm25_rank("Zeta", allowed_sources=None, limit=2) == []
    remaining = retriever.retrieve("Zeta", top_k=2, mode="hybrid")
    assert all(item.chunk.source != "second.pdf" for item in remaining)


def test_tokenize_keeps_compound_formula_variable_a() -> None:
    assert "a" not in tokenize("a force", remove_stopwords=True)
    compound = tokenize("v_a and f-a and s/a", remove_stopwords=True)
    assert "a" in compound
    assert "v_a" in compound
    assert "f-a" in compound


def test_reranker_reorders_candidates_and_can_be_disabled(tmp_path: Path) -> None:
    class FakeReranker:
        def __init__(self) -> None:
            self.calls = 0

        def score(self, query: str, texts: list[str]) -> list[float]:
            self.calls += 1
            return [10.0 if "WPH1301" in text else 1.0 for text in texts]

    pdf = make_pdf(
        tmp_path / "exam.pdf",
        [
            "General exam rules and reporting instructions.",
            "Physics WPH1301 exam date 17/10/2025 at 14:00.",
        ],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf)
    reranker = FakeReranker()
    retriever = HybridRetriever(store, reranker=reranker)

    ranked = retriever.retrieve("when is my exam?", top_k=2, mode="hybrid", use_reranker=True)
    assert reranker.calls == 1
    assert "WPH1301" in ranked[0].chunk.text
    assert ranked[0].score == 10.0

    bypassed = retriever.retrieve("when is my exam?", top_k=2, mode="hybrid", use_reranker=False)
    assert reranker.calls == 1
    assert len(bypassed) == 2


def test_bm25_handles_stopword_only_corpus_without_zero_division(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "stopwords.pdf", ["the and of to is"])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf, enable_ocr=False)
    retriever = HybridRetriever(store)
    assert retriever._bm25_rank("the", allowed_sources=None, limit=2) == []


def test_reranker_failure_falls_back_gracefully(tmp_path: Path) -> None:
    class FailingReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            raise RuntimeError("offline cache missing")

    pdf = make_pdf(
        tmp_path / "notes.pdf",
        ["Alpha page text.", "Beta page text."],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf, enable_ocr=False)
    retriever = HybridRetriever(store, reranker=FailingReranker())

    results = retriever.retrieve("Alpha", top_k=2, mode="hybrid", use_reranker=True)
    assert len(results) == 2
    assert retriever.last_rerank_error is not None
    assert "offline" in retriever.last_rerank_error


def test_retriever_matches_pdf_filename_terms(tmp_path: Path) -> None:
    doc_a = make_pdf(tmp_path / "November_2024_Results.pdf", ["Grade nine achieved."])
    doc_b = make_pdf(tmp_path / "Mechanics_Notes.pdf", ["Force equals mass times acceleration."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(doc_a)
    store.add_pdf(doc_b)
    retriever = HybridRetriever(store)

    hits = retriever.retrieve("November", top_k=2, mode="hybrid")
    assert hits
    assert hits[0].chunk.source == "November_2024_Results.pdf"


def test_reranker_receives_filename_stem_without_mutating_chunk_text(tmp_path: Path) -> None:
    class RecordingReranker:
        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def score(self, query: str, texts: list[str]) -> list[float]:
            self.seen_texts = list(texts)
            return [10.0 if "November_2024_Results:" in text else 1.0 for text in texts]

    doc_a = make_pdf(tmp_path / "November_2024_Results.pdf", ["Grade nine achieved."])
    doc_b = make_pdf(tmp_path / "Mechanics_Notes.pdf", ["Force equals mass times acceleration."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(doc_a)
    store.add_pdf(doc_b)
    reranker = RecordingReranker()
    retriever = HybridRetriever(store, reranker=reranker)

    hits = retriever.retrieve("November results", top_k=2, mode="hybrid", use_reranker=True)
    assert "November_2024_Results: Grade nine achieved." in reranker.seen_texts
    assert "Mechanics_Notes: Force equals mass times acceleration." in reranker.seen_texts
    assert hits[0].chunk.source == "November_2024_Results.pdf"
    assert hits[0].chunk.text == "Grade nine achieved."
    assert hits[0].score == 10.0


def _fake_fastembed_ce_modules(mock_ce):
    from types import ModuleType

    fastembed_module = ModuleType("fastembed")
    fastembed_module.__path__ = []
    rerank_module = ModuleType("fastembed.rerank")
    rerank_module.__path__ = []
    cross_encoder_module = ModuleType("fastembed.rerank.cross_encoder")
    cross_encoder_module.TextCrossEncoder = mock_ce
    fastembed_module.rerank = rerank_module
    rerank_module.cross_encoder = cross_encoder_module
    return {
        "fastembed": fastembed_module,
        "fastembed.rerank": rerank_module,
        "fastembed.rerank.cross_encoder": cross_encoder_module,
    }


def test_cross_encoder_reranker_loads_cached_model_locally_first(tmp_path: Path) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from local_pdf_rag.retriever import CrossEncoderReranker

    cache_dir = tmp_path / "fastembed-cache"
    fake_model = SimpleNamespace(
        rerank=MagicMock(return_value=iter([-1.24, -10.6]))
    )
    mock_ce = MagicMock(return_value=fake_model)
    reranker = CrossEncoderReranker(cache_dir=cache_dir)

    with patch.dict(sys.modules, _fake_fastembed_ce_modules(mock_ce)):
        first = reranker._get_model()
        second = reranker._get_model()
        scores = reranker.score("query", ["doc one", "doc two"])

    assert first is fake_model
    assert second is fake_model
    assert cache_dir.is_dir()
    mock_ce.assert_called_once_with(
        local_files_only=True,
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir=str(cache_dir),
        providers=["CPUExecutionProvider"],
    )
    fake_model.rerank.assert_called_once_with("query", ["doc one", "doc two"], batch_size=32)
    assert scores == [-1.24, -10.6]


@pytest.mark.parametrize(
    "cache_error",
    [
        ValueError("Could not load model Xenova/ms-marco-MiniLM-L-6-v2 from any source."),
        OSError("not in local cache"),
    ],
)
def test_cross_encoder_reranker_falls_back_on_cache_miss(
    tmp_path: Path, cache_error: Exception
) -> None:
    import sys
    from unittest.mock import MagicMock, call, patch

    from local_pdf_rag.retriever import CrossEncoderReranker

    cache_dir = tmp_path / "fastembed-cache"
    fake_model = object()
    mock_ce = MagicMock(side_effect=[cache_error, fake_model])
    reranker = CrossEncoderReranker(cache_dir=cache_dir, threads=2)

    with patch.dict(sys.modules, _fake_fastembed_ce_modules(mock_ce)):
        loaded = reranker._get_model()

    assert loaded is fake_model
    assert mock_ce.call_args_list == [
        call(
            local_files_only=True,
            model_name="Xenova/ms-marco-MiniLM-L-6-v2",
            cache_dir=str(cache_dir),
            providers=["CPUExecutionProvider"],
            threads=2,
        ),
        call(
            local_files_only=False,
            model_name="Xenova/ms-marco-MiniLM-L-6-v2",
            cache_dir=str(cache_dir),
            providers=["CPUExecutionProvider"],
            threads=2,
        ),
    ]


@pytest.mark.parametrize(
    "fatal_error",
    [
        RuntimeError("unexpected init failure"),
        ValueError("Model bad/model is not supported in TextCrossEncoder."),
    ],
)
def test_cross_encoder_reranker_does_not_fallback_on_non_cache_error(
    tmp_path: Path, fatal_error: Exception
) -> None:
    import sys
    from unittest.mock import MagicMock, patch

    from local_pdf_rag.retriever import CrossEncoderReranker

    cache_dir = tmp_path / "fastembed-cache"
    mock_ce = MagicMock(side_effect=fatal_error)
    reranker = CrossEncoderReranker(cache_dir=cache_dir)

    with (
        patch.dict(sys.modules, _fake_fastembed_ce_modules(mock_ce)),
        pytest.raises(type(fatal_error)),
    ):
        reranker._get_model()

    mock_ce.assert_called_once_with(
        local_files_only=True,
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir=str(cache_dir),
        providers=["CPUExecutionProvider"],
    )


def test_hybrid_retriever_rerank_respects_top_k_above_14(tmp_path: Path) -> None:
    from conftest import FakeEmbedder

    from local_pdf_rag.ingest import Chunk
    from local_pdf_rag.retriever import HybridRetriever
    from local_pdf_rag.store import VectorStore

    class _ScoreByIndexReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [float(idx) for idx in range(len(texts))]

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    chunks = [
        Chunk(f"notes.pdf::p{i + 1}::c0", "notes.pdf", i + 1, f"Physics topic {i} force mass.")
        for i in range(25)
    ]
    store.add_chunks("notes.pdf", chunks)

    retriever = HybridRetriever(store, reranker=_ScoreByIndexReranker())
    results = retriever.retrieve("force mass", top_k=20, mode="hybrid", use_reranker=True)
    assert len(results) == 20
