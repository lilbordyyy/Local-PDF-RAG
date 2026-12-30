"""Unit tests for persistent FAISS store and filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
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


def test_sqlite_fts_and_idmap_persistence(tmp_path: Path) -> None:
    import sqlite3

    import faiss

    from local_pdf_rag.ingest import Chunk

    pdf_path = make_pdf(
        tmp_path / "formula.pdf",
        ["W_net = delta KE, v^2 = u^2 + 2as, n-1."],
    )
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert store.add_pdf(pdf_path) == 1
    assert (
        store.add_chunks(
            "unicode_math.pdf",
            [
                Chunk(
                    "unicode_math.pdf::p1::c0",
                    "unicode_math.pdf",
                    1,
                    "Uncertainty Δx, standard deviation σ, resistance Ω, √x ± 1 ≥ 0.",
                )
            ],
        )
        == 1
    )

    db_path = data_dir / "index" / "library.db"
    assert db_path.is_file()
    assert not (data_dir / "index" / "chunks.json").exists()
    assert not (data_dir / "library").exists()
    assert isinstance(store._index, faiss.IndexIDMap2)

    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"w_net\"'"
        ).fetchone()[0] == 1
    finally:
        conn.close()

    reloaded = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert isinstance(reloaded._index, faiss.IndexIDMap2)
    for query in ("W_net", "net", "v^2", "n-1"):
        hits = reloaded.search_bm25(query, top_k=5)
        assert hits and hits[0].source == "formula.pdf", f"Missed FTS5 match for {query!r}"
    for query in ("Δx", "σ", "Ω", "√", "±", "≥"):
        hits = reloaded.search_bm25(query, top_k=5)
        assert hits and hits[0].source == "unicode_math.pdf", f"Missed FTS5 match for {query!r}"
    for tricky in (
        '" * - : (NEAR) NOT AND OR ^ [] \\',
        '"""',
        "NEAR/3 (foo OR NOT bar*)",
        "a:b -c +d",
    ):
        assert isinstance(reloaded.search_bm25(tricky, top_k=5), list)


def test_unchanged_pdf_is_skipped_unless_forced(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Unchanged PDF content."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    assert store.add_pdf(pdf_path) == 1
    assert store.is_pdf_unchanged(pdf_path) is True

    with patch.object(store.embedder, "embed", wraps=store.embedder.embed) as mock_embed:
        assert store.add_pdf(pdf_path) == 0
        assert store.last_add_skipped is True
        mock_embed.assert_not_called()
        assert store.add_pdf(pdf_path, force=True) == 1
        assert store.last_add_skipped is False


def test_delete_and_replace_use_idmap_without_full_rebuild(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha mechanics equations."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta optics refraction."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(pdf_a)
    store.add_pdf(pdf_b)

    with patch.object(store, "_rebuild_index", wraps=store._rebuild_index) as mock_rebuild:
        make_pdf(pdf_a, ["Updated alpha thermodynamics equations."])
        assert store.add_pdf(pdf_a) == 1
        assert store.delete_pdf("b.pdf") is True

    mock_rebuild.assert_not_called()
    assert store.list_pdfs() == [{"source": "a.pdf", "chunks": 1, "pages": 1}]
    assert store.search_bm25("Beta", top_k=5) == []
    assert store.search_bm25("thermodynamics", top_k=5)[0].source == "a.pdf"


def test_legacy_v2_store_auto_migrates_to_sqlite_and_idmap2(tmp_path: Path) -> None:
    import json

    import faiss

    data_dir = tmp_path / "store"
    lib_dir = data_dir / "library"
    idx_dir = data_dir / "index"
    lib_dir.mkdir(parents=True)
    idx_dir.mkdir(parents=True)

    embedder = FakeEmbedder()
    vec = embedder.embed(["legacy: Legacy momentum conservation text."])
    safe_id = "legacy_1234abcd_5678ef90"
    (lib_dir / f"{safe_id}.json").write_text(
        json.dumps(
            {
                "source": "legacy.pdf",
                "pages": [1],
                "sha256": "deadbeef",
                "chunks": [
                    {
                        "chunk_id": "legacy.pdf::p1::c0",
                        "source": "legacy.pdf",
                        "page": 1,
                        "text": "Legacy momentum conservation text.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    np.save(lib_dir / f"{safe_id}.npy", vec)
    (lib_dir / "manifest.json").write_text(
        json.dumps({"legacy.pdf": safe_id}), encoding="utf-8"
    )
    (idx_dir / "meta.json").write_text(
        json.dumps({"embedding_model": "model-v2"}), encoding="utf-8"
    )

    class NamedEmbedder(FakeEmbedder):
        model_name = "model-v2"

    migrated = VectorStore(data_dir=data_dir, embedder=NamedEmbedder())
    assert (idx_dir / "library.db").is_file()
    assert isinstance(migrated._index, faiss.IndexIDMap2)
    assert migrated.list_pdfs() == [{"source": "legacy.pdf", "chunks": 1, "pages": 1}]
    assert migrated.search_bm25("momentum", top_k=5)[0].source == "legacy.pdf"
    assert migrated.search("momentum", top_k=5)[0].chunk.source == "legacy.pdf"

    # Deleting after migration must not re-import legacy manifest.json on reload.
    assert migrated.delete_pdf("legacy.pdf") is True
    reopened = VectorStore(data_dir=data_dir, embedder=NamedEmbedder())
    assert reopened.list_pdfs() == []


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


def test_embedding_model_mismatch_and_corrupt_index_rebuild(tmp_path: Path) -> None:
    import sqlite3

    from local_pdf_rag.store import EmbeddingModelMismatchError

    class NamedEmbedder(FakeEmbedder):
        def __init__(self, model_name: str) -> None:
            super().__init__()
            self.model_name = model_name

    pdf_path = make_pdf(tmp_path / "doc.pdf", ["Thermodynamics entropy page one."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=NamedEmbedder("model-a"))
    assert store.add_pdf(pdf_path) == 1

    with pytest.raises(EmbeddingModelMismatchError):
        VectorStore(data_dir=data_dir, embedder=NamedEmbedder("model-b"))

    # Corrupt FAISS index file; reloading with the matching model rebuilds from library.db.
    (data_dir / "index" / "faiss.index").write_bytes(b"corrupt")
    rebuilt = VectorStore(data_dir=data_dir, embedder=NamedEmbedder("model-a"))
    assert len(rebuilt.chunks) == 1
    assert rebuilt.search("entropy", top_k=1)[0].chunk.source == "doc.pdf"
    conn = sqlite3.connect(data_dir / "index" / "library.db")
    try:
        stored = conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_model'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert stored == "model-a"


def test_page_range_merge_rejects_different_pdf_hash(tmp_path: Path) -> None:
    pdf_a = make_pdf(tmp_path / "notes.pdf", ["First document page one."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    assert store.add_pdf(pdf_a, page_range=(1, 1), enable_ocr=False) == 1

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    pdf_b = make_pdf(other_dir / "notes.pdf", ["Different file page one.", "Page two."])
    with pytest.raises(ValueError, match="differs from the existing indexed copy"):
        store.add_pdf(pdf_b, page_range=(2, 2), enable_ocr=False)


def test_chunk_sort_key_orders_numeric_chunk_indices() -> None:
    from local_pdf_rag.ingest import Chunk
    from local_pdf_rag.store import _chunk_sort_key

    chunks = [
        Chunk("doc.pdf::p1::c10", "doc.pdf", 1, "ten"),
        Chunk("doc.pdf::p1::c2", "doc.pdf", 1, "two"),
        Chunk("doc.pdf::p1::c1", "doc.pdf", 1, "one"),
    ]
    ordered = sorted(chunks, key=_chunk_sort_key)
    assert [c.text for c in ordered] == ["one", "two", "ten"]


def test_batch_persists_all_pdfs_without_full_rebuild(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha kinematics formula."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta thermodynamics law."])
    pdf_c = make_pdf(tmp_path / "c.pdf", ["Gamma wave interference."])

    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=data_dir, embedder=embedder)

    with (
        patch.object(store, "_rebuild_index", wraps=store._rebuild_index) as mock_rebuild,
        store.batch(),
    ):
        assert store.add_pdf(pdf_a) == 1
        assert store.add_pdf(pdf_b) == 1
        assert store.add_pdf(pdf_c) == 1

    assert mock_rebuild.call_count == 0
    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    assert [item["source"] for item in reloaded.list_pdfs()] == ["a.pdf", "b.pdf", "c.pdf"]


def test_list_pdfs_uses_in_memory_summaries(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Page one.", "Page two."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)

    with patch.object(Path, "read_text", side_effect=AssertionError("Unexpected disk read")):
        assert store.list_pdfs() == [{"source": "notes.pdf", "chunks": 2, "pages": 2}]


def test_search_all_sources_uses_unfiltered_faiss_fast_path(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["One two three."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Four five six."])
    pdf_c = make_pdf(tmp_path / "c.pdf", ["Seven eight nine."])

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    with store.batch():
        store.add_pdf(pdf_a, enable_ocr=False)
        store.add_pdf(pdf_b, enable_ocr=False)
        store.add_pdf(pdf_c, enable_ocr=False)

    assert store._index is not None
    with patch.object(store._index, "search", wraps=store._index.search) as mock_search:
        store.search("one", top_k=1, sources=["a.pdf", "b.pdf", "c.pdf"])

    assert mock_search.call_args.args[1] == 1


def test_corrupt_manifest_raises_instead_of_wiping_library(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    lib_dir = data_dir / "library"
    lib_dir.mkdir(parents=True)
    (lib_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Library manifest could not be read"):
        VectorStore(data_dir=data_dir, embedder=FakeEmbedder())


def test_batch_failure_cleans_up_staged_files_and_keeps_manifest(tmp_path: Path) -> None:
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha kinematics formula."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta thermodynamics law."])

    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(pdf_a)
    before_files = sorted(p.name for p in (data_dir / "files").iterdir())

    with pytest.raises(RuntimeError, match="boom"):
        with store.batch():
            store.add_pdf(pdf_b)
            raise RuntimeError("boom")

    after_files = sorted(p.name for p in (data_dir / "files").iterdir())
    assert after_files == before_files
    assert [item["source"] for item in store.list_pdfs()] == ["a.pdf"]


def test_add_new_pdf_uses_incremental_append_without_full_rebuild(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha kinematics formula."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta thermodynamics law."])

    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=data_dir, embedder=embedder)
    store.add_pdf(pdf_a)

    with patch.object(store, "_rebuild_index", wraps=store._rebuild_index) as mock_rebuild:
        store.add_pdf(pdf_b)

    mock_rebuild.assert_not_called()
    assert [item["source"] for item in store.list_pdfs()] == ["a.pdf", "b.pdf"]
    assert store.search("thermodynamics", top_k=1)[0].chunk.source == "b.pdf"

    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    assert [item["source"] for item in reloaded.list_pdfs()] == ["a.pdf", "b.pdf"]


def test_batch_append_on_existing_store_skips_full_rebuild(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha kinematics formula."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta thermodynamics law."])
    pdf_c = make_pdf(tmp_path / "c.pdf", ["Gamma wave interference."])

    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=data_dir, embedder=embedder)
    store.add_pdf(pdf_a)

    with (
        patch.object(store, "_rebuild_index", wraps=store._rebuild_index) as mock_rebuild,
        store.batch(),
    ):
        store.add_pdf(pdf_b)
        store.add_pdf(pdf_c)

    mock_rebuild.assert_not_called()
    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    assert [item["source"] for item in reloaded.list_pdfs()] == ["a.pdf", "b.pdf", "c.pdf"]


def test_filtered_search_uses_id_selector_with_bounded_k(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha page one.", "Alpha page two."])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta page one.", "Beta page two."])
    pdf_c = make_pdf(tmp_path / "c.pdf", ["Gamma page one.", "Gamma page two."])

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    with store.batch():
        store.add_pdf(pdf_a, enable_ocr=False)
        store.add_pdf(pdf_b, enable_ocr=False)
        store.add_pdf(pdf_c, enable_ocr=False)

    assert store._index is not None
    with patch.object(store._index, "search", wraps=store._index.search) as mock_search:
        results = store.search("Alpha", top_k=1, sources=["a.pdf"])

    assert mock_search.call_args.args[1] == 1
    assert "params" in mock_search.call_args.kwargs
    assert len(results) == 1
    assert results[0].chunk.source == "a.pdf"


def test_filtered_search_unknown_source_skips_embedding(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha page one."])
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=tmp_path / "store", embedder=embedder)
    store.add_pdf(pdf_a, enable_ocr=False)

    with patch.object(embedder, "embed", wraps=embedder.embed) as mock_embed:
        results = store.search("energy", top_k=5, sources=["unknown.pdf"])

    assert results == []
    mock_embed.assert_not_called()


def test_corrupt_faiss_index_is_rebuilt_during_add_and_delete_without_deadlock(
    tmp_path: Path,
) -> None:
    import threading

    first = make_pdf(tmp_path / "first.pdf", ["First document about momentum."])
    second = make_pdf(tmp_path / "second.pdf", ["Second document about acceleration."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(first)
    (data_dir / "index" / "faiss.index").write_bytes(b"corrupt")

    errors: list[BaseException] = []

    def mutate_store() -> None:
        try:
            assert store.add_pdf(second) == 1
            assert store.delete_pdf("first.pdf")
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=mutate_store, daemon=True)
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive(), "store mutation deadlocked while rebuilding a corrupt index"
    assert errors == []
    reloaded = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert [entry["source"] for entry in reloaded.list_pdfs()] == ["second.pdf"]
    assert reloaded.search("acceleration", top_k=1)[0].chunk.source == "second.pdf"


def test_append_persist_failure_recovers_index_and_raises_cleanly(tmp_path: Path) -> None:
    from unittest.mock import patch

    first = make_pdf(tmp_path / "first.pdf", ["First document about momentum."])
    second = make_pdf(tmp_path / "second.pdf", ["Second document about acceleration."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(first)
    persist_index = store._persist_index
    fail_once = True

    def fail_after_corrupting_index(index) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            store.faiss_index_path.write_bytes(b"corrupt after overwrite")
            raise RuntimeError("persist failure")
        persist_index(index)

    with patch.object(store, "_persist_index", side_effect=fail_after_corrupting_index):
        with pytest.raises(RuntimeError, match="persist failure"):
            store.add_pdf(second)

    assert [entry["source"] for entry in store.list_pdfs()] == ["first.pdf"]
    reloaded = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert [entry["source"] for entry in reloaded.list_pdfs()] == ["first.pdf"]
    assert reloaded.search("momentum", top_k=1)[0].chunk.source == "first.pdf"
    assert not list((data_dir / "files").glob("second*.pdf"))


def test_repeated_source_in_batch_leaves_no_staged_file_orphans(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Notes about conservation of energy."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())

    with store.batch():
        store.add_pdf(pdf_path, force=True)
        store.add_pdf(pdf_path, force=True)

    active_ids = set(store._manifest.values())
    assert len(active_ids) == 1
    assert {path.stem for path in (data_dir / "files").glob("*.pdf")} == active_ids

    with pytest.raises(RuntimeError, match="rollback"):
        with store.batch():
            store.add_pdf(pdf_path, force=True)
            store.add_pdf(pdf_path, force=True)
            raise RuntimeError("rollback")

    active_ids = set(store._manifest.values())
    assert {path.stem for path in (data_dir / "files").glob("*.pdf")} == active_ids


def test_non_batch_manifest_failure_cleans_staged_files(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Notes about conservation of energy."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())

    with (
        patch.object(store, "_persist_index", side_effect=RuntimeError("persist failure")),
        pytest.raises(RuntimeError, match="persist failure"),
    ):
        store.add_pdf(pdf_path)

    assert list((data_dir / "files").glob("*.pdf")) == []
    assert store.list_pdfs() == []


def test_fastembed_embedder_loads_cached_model_locally_first(tmp_path: Path) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from local_pdf_rag.store import FastEmbedEmbedder

    cache_dir = tmp_path / "fastembed-cache"
    fake_model = SimpleNamespace(
        embed=MagicMock(return_value=iter([[3.0, 4.0], [0.0, 2.0]]))
    )
    mock_embedding = MagicMock(return_value=fake_model)
    embedder = FastEmbedEmbedder(cache_dir=cache_dir)

    fake_module = SimpleNamespace(TextEmbedding=mock_embedding)
    with patch.dict(sys.modules, {"fastembed": fake_module}):
        first = embedder._get_model()
        second = embedder._get_model()
        vectors = embedder.embed(["first", "second"])

    assert first is fake_model
    assert second is fake_model
    assert cache_dir.is_dir()
    mock_embedding.assert_called_once_with(
        local_files_only=True,
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(cache_dir),
        providers=["CPUExecutionProvider"],
    )
    fake_model.embed.assert_called_once_with(["first", "second"], batch_size=64)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])


@pytest.mark.parametrize(
    "cache_error",
    [
        ValueError("Could not load model BAAI/bge-small-en-v1.5 from any source."),
        OSError("not in local cache"),
    ],
)
def test_fastembed_embedder_falls_back_on_cache_miss(
    tmp_path: Path, cache_error: Exception
) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock, call, patch

    from local_pdf_rag.store import FastEmbedEmbedder

    cache_dir = tmp_path / "fastembed-cache"
    fake_model = object()
    mock_embedding = MagicMock(side_effect=[cache_error, fake_model])
    embedder = FastEmbedEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=cache_dir,
        threads=4,
    )

    fake_module = SimpleNamespace(TextEmbedding=mock_embedding)
    with patch.dict(sys.modules, {"fastembed": fake_module}):
        loaded = embedder._get_model()

    assert loaded is fake_model
    assert mock_embedding.call_args_list == [
        call(
            local_files_only=True,
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=str(cache_dir),
            providers=["CPUExecutionProvider"],
            threads=4,
        ),
        call(
            local_files_only=False,
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=str(cache_dir),
            providers=["CPUExecutionProvider"],
            threads=4,
        ),
    ]


@pytest.mark.parametrize(
    "fatal_error",
    [
        RuntimeError("unexpected init failure"),
        ValueError("Model bad/model is not supported in TextEmbedding."),
    ],
)
def test_fastembed_embedder_does_not_fallback_on_non_cache_error(
    tmp_path: Path, fatal_error: Exception
) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from local_pdf_rag.store import FastEmbedEmbedder

    cache_dir = tmp_path / "fastembed-cache"
    mock_embedding = MagicMock(side_effect=fatal_error)
    embedder = FastEmbedEmbedder(cache_dir=cache_dir)

    fake_module = SimpleNamespace(TextEmbedding=mock_embedding)
    with (
        patch.dict(sys.modules, {"fastembed": fake_module}),
        pytest.raises(type(fatal_error)),
    ):
        embedder._get_model()

    mock_embedding.assert_called_once_with(
        local_files_only=True,
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(cache_dir),
        providers=["CPUExecutionProvider"],
    )


def test_partial_page_range_is_not_skipped_until_full_index(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "book.pdf",
        ["Page one physics.", "Page two forces.", "Page three energy.", "Page four power."],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())

    assert store.add_pdf(pdf_path, page_range=(1, 2), enable_ocr=False) == 2
    assert store.is_pdf_unchanged(pdf_path) is False

    assert store.add_pdf(pdf_path, page_range=(3, 4), enable_ocr=False) == 2
    assert sorted(chunk.page for chunk in store.chunks) == [1, 2, 3, 4]
    assert store.is_pdf_unchanged(pdf_path) is False

    assert store.add_pdf(pdf_path, enable_ocr=False) == 4
    assert store.last_add_skipped is False
    assert store.is_pdf_unchanged(pdf_path) is True

    assert store.add_pdf(pdf_path, enable_ocr=False) == 0
    assert store.last_add_skipped is True


def test_legacy_db_missing_is_partial_column_migrates_cleanly(tmp_path: Path) -> None:
    import sqlite3

    pdf_path = make_pdf(tmp_path / "legacy.pdf", ["Legacy page content."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)

    # Recreate documents table without is_partial to simulate a pre-audit DB.
    conn = sqlite3.connect(str(store.db_path))
    conn.executescript(
        """
        PRAGMA foreign_keys = OFF;
        CREATE TABLE documents_old (
            source TEXT PRIMARY KEY,
            safe_id TEXT NOT NULL,
            sha256 TEXT,
            pages INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO documents_old(source, safe_id, sha256, pages)
            SELECT source, safe_id, sha256, pages FROM documents;
        DROP TABLE documents;
        ALTER TABLE documents_old RENAME TO documents;
        PRAGMA foreign_keys = ON;
        """
    )
    conn.commit()
    conn.close()

    reloaded = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert reloaded.is_pdf_unchanged(pdf_path) is True
    assert [entry["source"] for entry in reloaded.list_pdfs()] == ["legacy.pdf"]


def test_batch_keyboard_interrupt_rolls_back_and_cleans_staged_pdfs(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "interrupt.pdf", ["Content interrupted mid-batch."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())

    with pytest.raises(KeyboardInterrupt):
        with store.batch():
            store.add_pdf(pdf_path, enable_ocr=False)
            raise KeyboardInterrupt()

    assert store.list_pdfs() == []
    assert list((data_dir / "files").glob("*.pdf")) == []


def test_zero_byte_library_db_loads_as_empty_store(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    (data_dir / "index").mkdir(parents=True, exist_ok=True)
    (data_dir / "index" / "library.db").write_bytes(b"")

    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert store.list_pdfs() == []
    assert store.chunks == ()


def test_same_count_faiss_sqlite_id_desync_rebuilds_index_on_load(tmp_path: Path) -> None:
    import faiss

    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        ["Linear momentum equals mass times velocity in closed systems."],
    )
    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=data_dir, embedder=embedder)
    assert store.add_pdf(pdf_path, enable_ocr=False) == 1

    # Simulate a crash/restore leaving faiss.index with the same ntotal (1)
    # but a stale chunk rowid (999) that does not exist in library.db.
    stale_index = faiss.IndexIDMap2(faiss.IndexFlatIP(embedder.dim))
    stale_vec = embedder.embed(["notes: Linear momentum equals mass times velocity."])
    stale_index.add_with_ids(stale_vec, np.asarray([999], dtype=np.int64))
    (data_dir / "index" / "faiss.index").write_bytes(
        faiss.serialize_index(stale_index).tobytes()
    )

    reloaded = VectorStore(data_dir=data_dir, embedder=embedder)
    hits = reloaded.search("momentum velocity", top_k=3)
    assert len(hits) == 1
    assert hits[0].chunk.source == "notes.pdf"


def test_keyboard_interrupt_during_add_and_delete_rolls_back_faiss_and_files(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch

    first = make_pdf(tmp_path / "first.pdf", ["First document about momentum conservation."])
    second = make_pdf(tmp_path / "second.pdf", ["Second document about acceleration laws."])
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(first, enable_ocr=False)
    before_index_bytes = store.faiss_index_path.read_bytes()
    before_files = sorted(p.name for p in (data_dir / "files").glob("*.pdf"))

    # Interrupt during non-batch add_pdf persist must roll back FAISS, memory, and staged PDF.
    persist_index = store._persist_index
    fail_once = True

    def interrupt_after_corrupt_write(index) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            store.faiss_index_path.write_bytes(b"partial write")
            raise KeyboardInterrupt()
        persist_index(index)

    with (
        patch.object(store, "_persist_index", side_effect=interrupt_after_corrupt_write),
        pytest.raises(KeyboardInterrupt),
    ):
        store.add_pdf(second, enable_ocr=False)

    assert sorted(p.name for p in (data_dir / "files").glob("*.pdf")) == before_files
    assert store.faiss_index_path.read_bytes() == before_index_bytes
    assert [entry["source"] for entry in store.list_pdfs()] == ["first.pdf"]
    assert store.search("momentum", top_k=1)[0].chunk.source == "first.pdf"

    # Now add second normally, then interrupt during delete_pdf persist.
    store.add_pdf(second, enable_ocr=False)
    before_del_bytes = store.faiss_index_path.read_bytes()
    fail_del = True

    def interrupt_delete(index) -> None:
        nonlocal fail_del
        if fail_del:
            fail_del = False
            store.faiss_index_path.write_bytes(b"partial delete write")
            raise KeyboardInterrupt()
        persist_index(index)

    with (
        patch.object(store, "_persist_index", side_effect=interrupt_delete),
        pytest.raises(KeyboardInterrupt),
    ):
        store.delete_pdf("second.pdf")

    assert store.faiss_index_path.read_bytes() == before_del_bytes
    assert sorted(entry["source"] for entry in store.list_pdfs()) == ["first.pdf", "second.pdf"]
    assert store.search("acceleration", top_k=1)[0].chunk.source == "second.pdf"


def test_add_pdf_handles_consecutive_dots_in_filename(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "Chapter 1..3 Notes...pdf",
        ["Kinematics relates displacement, velocity, and acceleration."],
    )
    data_dir = tmp_path / "store"
    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert store.add_pdf(pdf_path, enable_ocr=False) == 1
    assert store.list_pdfs() == [{"source": "Chapter 1..3 Notes...pdf", "chunks": 1, "pages": 1}]
    stored_pdf = store.get_pdf_path("Chapter 1..3 Notes...pdf")
    assert stored_pdf is not None and stored_pdf.exists()
    assert ".." not in stored_pdf.name


def test_apply_documents_preserves_existing_docs_when_index_is_none(tmp_path: Path) -> None:
    first = make_pdf(tmp_path / "first.pdf", ["Alpha momentum conservation law."])
    second = make_pdf(tmp_path / "second.pdf", ["Beta thermodynamics entropy law."])
    data_dir = tmp_path / "store"
    embedder = FakeEmbedder()
    store = VectorStore(data_dir=data_dir, embedder=embedder)
    store.add_pdf(first, enable_ocr=False)

    # Simulate an in-memory None index while first.pdf still exists in SQLite.
    store._index = None
    store.add_pdf(second, enable_ocr=False)

    assert store._index is not None
    assert store._index.ntotal == 2
    assert store.search("momentum", top_k=1)[0].chunk.source == "first.pdf"
    assert store.search("entropy", top_k=1)[0].chunk.source == "second.pdf"
