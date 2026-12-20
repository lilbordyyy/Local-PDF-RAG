"""Unit tests for persistent FAISS store and filtering."""

from __future__ import annotations

from pathlib import Path

from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.store import VectorStore


def test_add_search_and_persist_across_reload(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "Physics_Ch4.pdf",
        [
            "Coulomb law describes electric force between point charges.",
            "Ohms law relates voltage current and resistance in circuits.",
        ],
    )
    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()

    store = VectorStore(data_dir=data_dir, embedder=embedder)
    added = store.add_pdf(pdf_path)
    assert added == 2

    # Reload from disk into a fresh instance without re-indexing.
    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    assert reloaded.list_pdfs() == [{"source": "Physics_Ch4.pdf", "chunks": 2, "pages": 2}]

    results = reloaded.search("voltage current resistance", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.source == "Physics_Ch4.pdf"
    assert results[0].chunk.page == 2
    assert results[0].score > results[1].score


def test_search_filters_by_source(tmp_path: Path) -> None:
    physics = make_pdf(tmp_path / "physics.pdf", ["Quantum photon energy depends on frequency."])
    biology = make_pdf(tmp_path / "biology.pdf", ["Cell mitochondria produce ATP energy."])

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(physics)
    store.add_pdf(biology)

    only_bio = store.search("energy", top_k=5, sources=["biology.pdf"])
    assert len(only_bio) == 1
    assert only_bio[0].chunk.source == "biology.pdf"

    missing = store.search("energy", top_k=5, sources=["unknown.pdf"])
    assert missing == []


def test_delete_pdf_keeps_other_documents_and_persists(tmp_path: Path) -> None:
    first = make_pdf(tmp_path / "first.pdf", ["Linear algebra uses matrices and vectors."])
    second = make_pdf(tmp_path / "second.pdf", ["Calculus studies derivatives and integrals."])
    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()

    store = VectorStore(data_dir=data_dir, embedder=embedder)
    store.add_pdf(first)
    store.add_pdf(second)

    assert store.delete_pdf("missing.pdf") is False
    assert store.delete_pdf("first.pdf") is True

    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    assert reloaded.list_pdfs() == [{"source": "second.pdf", "chunks": 1, "pages": 1}]
    assert reloaded.search("matrices vectors", top_k=5)[0].chunk.source == "second.pdf"

    assert reloaded.delete_pdf("second.pdf") is True
    assert reloaded.list_pdfs() == []
    assert reloaded.search("derivatives", top_k=5) == []


def test_reindexing_replaces_old_chunks(tmp_path: Path) -> None:
    pdf_path = tmp_path / "notes.pdf"
    make_pdf(pdf_path, ["Old topic about glaciers and ice sheets."])

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path)

    make_pdf(pdf_path, ["New topic about volcanoes and magma chambers."])
    store.add_pdf(pdf_path)

    assert store.list_pdfs() == [{"source": "notes.pdf", "chunks": 1, "pages": 1}]
    results = store.search("volcanoes magma", top_k=5)
    assert len(results) == 1
    assert "volcanoes" in results[0].chunk.text.lower()


def test_empty_sources_filter_returns_empty(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Kinetic energy equals half m v squared."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path)
    assert store.search("kinetic energy", top_k=5, sources=[]) == []


def test_failed_reindex_preserves_existing_document(tmp_path: Path) -> None:
    pdf_path = tmp_path / "notes.pdf"
    make_pdf(pdf_path, ["Original saved document about inertia."])

    class FailingEmbedder(FakeEmbedder):
        def embed(self, texts: list[str]):
            raise RuntimeError("boom")

    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(pdf_path)

    failing_store = VectorStore(data_dir=data_dir, embedder=FailingEmbedder())
    make_pdf(pdf_path, ["Updated text that fails to embed."])
    try:
        failing_store.add_pdf(pdf_path)
    except RuntimeError:
        pass

    reloaded = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert reloaded.list_pdfs() == [{"source": "notes.pdf", "chunks": 1, "pages": 1}]
    assert "inertia" in reloaded.search("inertia", top_k=3)[0].chunk.text.lower()


def test_manifest_path_traversal_is_ignored(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    lib_dir = data_dir / "library"
    lib_dir.mkdir(parents=True)
    outside = data_dir / "secret.json"
    outside.write_text('{"keep": true}', encoding="utf-8")
    (lib_dir / "manifest.json").write_text('{"evil.pdf": "../secret"}', encoding="utf-8")

    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert store.list_pdfs() == []
    assert store.delete_pdf("evil.pdf") is False
    assert outside.exists()


def test_add_empty_chunks_preserves_existing_pdf(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Conservation of momentum holds."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    assert store.add_pdf(pdf_path) == 1
    assert store.add_chunks("notes.pdf", []) == 0
    assert store.list_pdfs() == [{"source": "notes.pdf", "chunks": 1, "pages": 1}]


def test_page_range_merge_preserves_other_pages_and_rotates_id(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "book.pdf",
        [
            "Page one kinematics notes.",
            "Page two dynamics notes.",
            "Page three energy notes.",
        ],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    assert store.add_pdf(pdf_path, page_range=(1, 1)) == 1
    first_id = store._manifest["book.pdf"]

    assert store.add_pdf(pdf_path, page_range=(3, 3)) == 1
    second_id = store._manifest["book.pdf"]

    assert first_id != second_id
    assert store.list_pdfs() == [{"source": "book.pdf", "chunks": 2, "pages": 2}]
    pages = sorted(c.page for c in store.chunks)
    assert pages == [1, 3]


