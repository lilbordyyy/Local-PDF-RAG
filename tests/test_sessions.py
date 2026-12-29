"""Offline unit and AppTest UI tests for persistent sessions, collections, and Markdown export."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.sessions import (
    CollectionStore,
    SessionStore,
    auto_title,
    build_markdown_export,
)
from local_pdf_rag.store import VectorStore

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_session_reload_rename_delete_and_png_stripping(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    assert store.list() == []
    assert not (tmp_path / "sessions").exists()

    session = store.create("Physics")
    session["turns"] = [
        {
            "question": "What is force?",
            "answer": "A push or pull [notes.pdf, p. 2].",
            "found": True,
            "citations": ["notes.pdf, p. 2"],
            "thumb": b"\x89PNG\r\n\x1a\n",
            "raw_blob": b"binary-bytes",
            "sources": [
                {
                    "source": "notes.pdf",
                    "page": 2,
                    "text": "Force equals mass times acceleration.",
                    "thumb": b"\x89PNG\r\n\x1a\n",
                }
            ],
        }
    ]
    store.save(session)

    reloaded = store.load(session["id"])
    assert reloaded["title"] == "Physics"
    assert reloaded["turns"][0]["answer"] == "A push or pull [notes.pdf, p. 2]."
    assert "thumb" not in reloaded["turns"][0]
    assert "raw_blob" not in reloaded["turns"][0]
    assert "thumb" not in reloaded["turns"][0]["sources"][0]
    raw = (tmp_path / "sessions" / f"{session['id']}.json").read_text(encoding="utf-8")
    assert "PNG" not in raw
    assert "binary-bytes" not in raw

    # Corrupt session files are skipped safely when listing.
    (tmp_path / "sessions" / "broken.json").write_text("{not-json", encoding="utf-8")
    assert [item["id"] for item in store.list()] == [session["id"]]
    summaries = store.list_summaries()
    assert [item["id"] for item in summaries] == [session["id"]]
    assert summaries[0]["title"] == "Physics"
    assert "turns" not in summaries[0]
    assert store.index_path.exists()

    # Corrupt index file is rebuilt cleanly on next list_summaries() call.
    store.index_path.write_text("{broken", encoding="utf-8")
    assert [item["id"] for item in store.list_summaries()] == [session["id"]]

    renamed = store.rename(session["id"], "Mechanics")
    assert renamed["title"] == "Mechanics"
    assert store.load(session["id"])["title"] == "Mechanics"
    assert store.list_summaries()[0]["title"] == "Mechanics"
    assert store.delete(session["id"]) is True
    assert store.delete(session["id"]) is False
    assert store.list() == []
    assert store.list_summaries() == []


def test_session_and_collection_ids_reject_path_traversal(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    for bad_id in ("../evil", "bad/id", r"bad\id", "CON", "nul", "", "a..b"):
        with pytest.raises(ValueError):
            store.load(bad_id)
    with pytest.raises(ValueError):
        store.rename("bad/id", "Unsafe")

    collections = CollectionStore(tmp_path)
    for bad_name in ("../Physics", "a/b", r"a\b", "   ", "bad..name", "bad:name"):
        with pytest.raises(ValueError):
            collections.create(bad_name)

    # Normal multi-word study collection names are accepted and normalized.
    created = collections.create("  A2   Physics  ")
    assert "A2 Physics" in created


def test_collection_assignment_and_vectorstore_delete_cleanup(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    pdf_a = make_pdf(tmp_path / "mechanics.pdf", ["Linear momentum equals mass times velocity."])
    pdf_b = make_pdf(tmp_path / "optics.pdf", ["Snell law describes light refraction."])

    vstore = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    vstore.add_pdf(pdf_a, enable_ocr=False)
    vstore.add_pdf(pdf_b, enable_ocr=False)

    cstore = CollectionStore(data_dir)
    cstore.create("Physics")
    cstore.assign("Physics", "mechanics.pdf")
    cstore.assign("Physics", "optics.pdf")
    cstore.create("Revision", ["mechanics.pdf"])

    assert cstore.load()["Physics"] == ["mechanics.pdf", "optics.pdf"]
    assert cstore.load()["Revision"] == ["mechanics.pdf"]

    # Deleting a PDF from VectorStore automatically cleans up stale collection refs.
    assert vstore.delete_pdf("mechanics.pdf") is True
    reloaded = cstore.load()
    assert reloaded["Physics"] == ["optics.pdf"]
    assert reloaded["Revision"] == []

    assert cstore.delete("Physics") == {"Revision": []}
    assert cstore.delete("Revision") == {}
    assert json.loads(cstore.path.read_text(encoding="utf-8")) == {}


def test_markdown_export_sanitizes_links_images_and_details_breakout() -> None:
    session = {
        "title": "Study <script>alert(1)</script>",
        "active_sources": ["notes.pdf"],
        "turns": [
            {
                "question": "What happens?",
                "answer": (
                    "See [click](https://evil.example) and ![exfil](https://evil.example/x) "
                    "and <https://evil.example/auto> [notes.pdf, p. 2]. </details>"
                ),
                "citations": ["notes.pdf, p. 2"],
                "sources": [
                    {
                        "source": "<notes>.pdf",
                        "page": 2,
                        "text": (
                            "</details><script>alert(1)</script> "
                            "![img](https://evil.example/p.png)"
                        ),
                        "thumb": b"\x89PNG",
                    }
                ],
            }
        ],
    }
    markdown = build_markdown_export(session)
    assert "# Study &lt;script&gt;alert(1)&lt;/script&gt;" in markdown
    assert "https://evil.example" not in markdown
    assert "[image: exfil]" in markdown
    assert "[image: img]" in markdown
    assert "[link omitted]" in markdown
    assert "&lt;/details&gt;" in markdown
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markdown
    assert "- `notes.pdf, p. 2`" in markdown
    assert markdown.count("</details>") == 1
    assert auto_title("   What is   Newton's second law?  ") == "What is Newton's second law?"


def test_sanitize_markdown_and_export_block_html_and_protocol_relative_links() -> None:
    from local_pdf_rag.sessions import sanitize_markdown_output

    raw = (
        '<img src="https://evil.example/x"> '
        "<script>alert(1)</script> "
        "[x](//evil.example) "
        "[x](<javascript:alert(1)>) "
        "<file:///secret>"
    )
    cleaned = sanitize_markdown_output(raw)
    for forbidden in ("<img", "<script", "alert(1)", "//evil.example", "javascript:", "file:///"):
        assert forbidden not in cleaned

    exported = build_markdown_export(
        {
            "title": "Hardening",
            "turns": [{"question": "Q?", "answer": raw, "citations": [], "sources": []}],
        }
    )
    for forbidden in ("<img", "<script", "//evil.example", "javascript:", "file:///"):
        assert forbidden not in exported


def test_session_index_handles_external_create_and_delete(tmp_path: Path) -> None:
    import time

    store = SessionStore(tmp_path)
    first = store.create("First")
    assert [s["id"] for s in store.list_summaries()] == [first["id"]]

    # External session file written directly to disk (bypassing store.save).
    ext_id = "external123"
    ext_path = store.sessions_dir / f"{ext_id}.json"
    time.sleep(0.02)
    ext_path.write_text(
        json.dumps(
            {
                "id": ext_id,
                "title": "External",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-02T00:00:00+00:00",
                "turns": [],
            }
        ),
        encoding="utf-8",
    )

    # Saving another session must not hide the external session in list_summaries().
    second = store.create("Second")
    ids = {s["id"] for s in store.list_summaries()}
    assert ids == {first["id"], ext_id, second["id"]}

    # Deleting externally then deleting another session leaves zero phantom entries.
    ext_path.unlink()
    store.delete(second["id"])
    assert {s["id"] for s in store.list_summaries()} == {first["id"]}


@contextmanager
def _isolated_apptest_env(data_dir: Path, profile_path: Path, ollama_running: bool = False):
    import streamlit as st

    import local_pdf_rag.config as rag_config
    import local_pdf_rag.llm as rag_llm
    import local_pdf_rag.store as rag_store

    st.cache_data.clear()
    st.cache_resource.clear()
    status = rag_llm.OllamaStatus(
        running=ollama_running,
        models=["qwen2.5:1.5b"] if ollama_running else [],
    )
    try:
        with (
            patch.object(rag_config, "DEFAULT_DATA_DIR", data_dir),
            patch.object(rag_config, "DEFAULT_ACTIVE_PROFILE_PATH", profile_path),
            patch.object(
                rag_store,
                "FastEmbedEmbedder",
                side_effect=lambda *args, **kwargs: FakeEmbedder(),
            ),
            patch.object(
                rag_llm.OllamaClient,
                "_urlopen",
                side_effect=AssertionError("Live Ollama HTTP call is forbidden in unit tests"),
            ),
            patch.object(rag_llm.OllamaClient, "check_status", return_value=status),
            patch.object(
                rag_llm.OllamaClient,
                "get_model_info",
                side_effect=lambda model, **kwargs: rag_llm.ModelInfo(
                    model=model,
                    vision=False,
                    thinking=False,
                    context_length=2048,
                ),
            ),
        ):
            yield
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()


def test_app_persists_reloads_switches_renames_and_deletes_sessions(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    import local_pdf_rag.llm as rag_llm

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    pdf_path = make_pdf(
        tmp_path / "physics.pdf",
        ["Linear momentum equals mass times velocity in closed systems."],
    )
    seed_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    seed_store.add_pdf(pdf_path, enable_ocr=False)

    def _fake_answer(self, question, results, model, **kwargs):
        return rag_llm.AnswerResult(
            answer="Momentum equals mass times velocity [physics.pdf, p. 1].",
            citations=["physics.pdf, p. 1"],
            sources=results,
            model=model,
            found=True,
        )

    with (
        _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path, ollama_running=True),
        patch.object(rag_llm.OllamaClient, "answer", _fake_answer),
    ):
        # 1. Fresh run does not create empty session files on disk.
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)
        assert not at.exception
        assert SessionStore(data_dir).list() == []

        # 2. Asking a question auto-creates, auto-titles, and saves the session.
        at.chat_input[0].set_value("What is linear momentum?").run(timeout=15)
        assert not at.exception
        saved = SessionStore(data_dir).list()
        assert len(saved) == 1
        first_id = saved[0]["id"]
        assert saved[0]["title"] == "What is linear momentum?"
        assert len(saved[0]["turns"]) == 1
        assert saved[0]["active_sources"] == ["physics.pdf"]

        # 3. Fresh AppTest restart restores saved turns cleanly.
        at2 = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)
        assert not at2.exception
        assert len(at2.session_state["chat_history"]) == 1
        assert at2.session_state["active_session_id"] == first_id

        # 4. Rename session through the UI and verify persistence.
        at2.button(key="session_rename").click().run(timeout=15)
        assert not at2.exception
        at2.text_input(key="session_rename_title").set_value("Mechanics Review").run(timeout=15)
        at2.button(key="session_rename_save").click().run(timeout=15)
        assert not at2.exception
        assert SessionStore(data_dir).load(first_id)["title"] == "Mechanics Review"

        # 5. Create a New session, then switch back to the first session.
        at2.button(key="session_new").click().run(timeout=15)
        assert not at2.exception
        second_id = at2.session_state["active_session_id"]
        assert second_id != first_id
        assert at2.session_state["chat_history"] == []

        at2.selectbox(key="session_switch").select(first_id).run(timeout=15)
        assert not at2.exception
        assert at2.session_state["active_session_id"] == first_id
        assert len(at2.session_state["chat_history"]) == 1

        # 6. Delete the second session, then verify first session stays intact;
        # switching to second and deleting it should restore first session's turns.
        at2.selectbox(key="session_switch").select(second_id).run(timeout=15)
        assert at2.session_state["active_session_id"] == second_id
        at2.button(key="session_delete").click().run(timeout=15)
        assert not at2.exception
        assert at2.session_state["active_session_id"] == first_id
        assert len(at2.session_state["chat_history"]) == 1


def test_app_collections_filter_and_delete_cleanup_with_apptest(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    pdf_phys = make_pdf(tmp_path / "physics.pdf", ["Force equals mass times acceleration."])
    pdf_stat = make_pdf(tmp_path / "stats.pdf", ["Variance measures spread around the mean."])
    seed_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    seed_store.add_pdf(pdf_phys, enable_ocr=False)
    seed_store.add_pdf(pdf_stat, enable_ocr=False)

    with _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path):
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)
        assert not at.exception

        # Create a Physics collection and assign only physics.pdf to it.
        at.text_input(key="new_collection_name").set_value("Physics").run(timeout=15)
        at.button(key="create_collection").click().run(timeout=15)
        assert not at.exception
        assert "Physics" in CollectionStore(data_dir).load()

        at.multiselect(key="collection_sources::Physics").select("physics.pdf").run(timeout=15)
        at.button(key="save_collection::Physics").click().run(timeout=15)
        assert not at.exception
        assert CollectionStore(data_dir).load()["Physics"] == ["physics.pdf"]

        # One-click collection scope filter hides stats.pdf from the active PDF list.
        at.selectbox(key="collection_filter").select("Physics").run(timeout=15)
        assert not at.exception
        pdf_checkbox_labels = [
            cb.label for cb in at.sidebar.checkbox if cb.key and cb.key.startswith("filter::")
        ]
        assert pdf_checkbox_labels == ["physics.pdf"]

        # Deleting physics.pdf via sidebar cleans up collection references automatically.
        at.button(key="del::physics.pdf").click().run(timeout=15)
        assert not at.exception
        assert CollectionStore(data_dir).load()["Physics"] == []

        # Deleting the collection resets retrieval scope cleanly without Streamlit errors.
        at.button(key="delete_collection::Physics").click().run(timeout=15)
        assert not at.exception
        assert CollectionStore(data_dir).load() == {}
        assert at.selectbox(key="collection_filter").value == "All PDFs"
