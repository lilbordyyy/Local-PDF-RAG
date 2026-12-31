"""Offline tests for app helpers and setup_wizard CLI."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import setup_wizard  # noqa: E402

import app as rag_app  # noqa: E402


def test_save_uploaded_pdf_strips_windows_and_posix_paths(tmp_path: Path) -> None:
    uploaded = SimpleNamespace(name=r"C:\evil\path\chapter.pdf", getvalue=lambda: b"%PDF-1.4")
    dest = rag_app._save_uploaded_pdf(uploaded, tmp_path)
    assert dest == (tmp_path / "chapter.pdf").resolve()
    assert dest.read_bytes() == b"%PDF-1.4"

    bad = SimpleNamespace(name="..", getvalue=lambda: b"x")
    with pytest.raises(ValueError):
        rag_app._save_uploaded_pdf(bad, tmp_path)


def test_setup_wizard_writes_selected_profile_without_pull(tmp_path: Path, capsys) -> None:
    out_path = tmp_path / "hardware_profile.json"
    code = setup_wizard.main(
        [
            "--tier",
            "minimum",
            "--skip-sync",
            "--skip-pull",
            "--no-launch-hint",
            "--output-path",
            str(out_path),
        ]
    )
    assert code == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["tier"] == "minimum"
    assert saved["model"] == "qwen2.5:1.5b"
    assert "uv run streamlit run app.py" not in capsys.readouterr().out


def test_sanitize_markdown_output_blocks_images_and_external_links() -> None:
    raw = "See ![exfil](https://evil.example/leak?q=1) and [click](https://evil.example)."
    cleaned = rag_app._sanitize_markdown_output(raw)
    assert "https://evil.example" not in cleaned
    assert "![" not in cleaned
    assert "[image: exfil]" in cleaned
    assert "click" in cleaned


def test_sanitize_markdown_output_neutralizes_reference_and_scheme_links() -> None:
    raw = (
        "![x][1]\n[1]: https://evil.example\n"
        "<https://evil.example>\n"
        "[run](javascript:alert(1)) [local](file:///secret.pdf)"
    )

    cleaned = rag_app._sanitize_markdown_output(raw)

    assert "[image: x]" in cleaned
    assert "[1]:" not in cleaned
    assert "https://evil.example" not in cleaned
    assert "[link omitted]" in cleaned
    assert "[run]" not in cleaned and "[local]" not in cleaned
    assert "javascript:" not in cleaned and "file:" not in cleaned


def test_save_uploaded_pdf_handles_reserved_names_and_illegal_chars(tmp_path: Path) -> None:
    reserved = SimpleNamespace(name="CON.pdf", getvalue=lambda: b"%PDF-1.4")
    dest = rag_app._save_uploaded_pdf(reserved, tmp_path)
    assert dest.name == "_CON.pdf"

    illegal = SimpleNamespace(name="ch1:2*?.pdf", getvalue=lambda: b"%PDF-1.4")
    dest2 = rag_app._save_uploaded_pdf(illegal, tmp_path)
    assert ":" not in dest2.name and "*" not in dest2.name and "?" not in dest2.name


@contextmanager
def _isolated_apptest_env(data_dir: Path, profile_path: Path):
    import streamlit as st
    from conftest import FakeEmbedder

    import local_pdf_rag.config as rag_config
    import local_pdf_rag.llm as rag_llm
    import local_pdf_rag.store as rag_store

    st.cache_data.clear()
    st.cache_resource.clear()
    try:
        with (
            patch.object(rag_config, "DEFAULT_DATA_DIR", data_dir),
            patch.object(rag_config, "DEFAULT_ACTIVE_PROFILE_PATH", profile_path),
            patch.object(
                rag_store,
                "FastEmbedEmbedder",
                side_effect=lambda *args, **kwargs: FakeEmbedder(),
            ) as mock_embedder_cls,
            patch.object(
                rag_llm.OllamaClient,
                "_urlopen",
                side_effect=AssertionError("Live Ollama HTTP call is forbidden in unit tests"),
            ) as mock_urlopen,
            patch.object(
                rag_llm.OllamaClient,
                "check_status",
                return_value=rag_llm.OllamaStatus(running=False, models=[]),
            ) as mock_check_status,
        ):
            yield SimpleNamespace(
                embedder_cls=mock_embedder_cls,
                urlopen=mock_urlopen,
                check_status=mock_check_status,
            )
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()


def test_app_renders_empty_state_with_apptest(tmp_path: Path) -> None:
    from conftest import FakeEmbedder
    from streamlit.testing.v1 import AppTest

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"

    with _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path) as mocks:
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)

    assert not at.exception
    mocks.urlopen.assert_not_called()
    mocks.check_status.assert_called_once()
    mocks.embedder_cls.assert_called_once()
    store = at.session_state["vector_store"]
    assert store.data_dir == data_dir
    assert isinstance(store.embedder, FakeEmbedder)
    assert any("local-pdf-rag" in t.value for t in at.title)
    assert any("Add a PDF on the left to get started." in info.value for info in at.info)
    assert not profile_path.exists()


def test_app_preserves_custom_hardware_profile_with_apptest(tmp_path: Path) -> None:
    from conftest import FakeEmbedder
    from streamlit.testing.v1 import AppTest

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    saved_profile = {
        "tier": "custom_gpu",
        "id": "custom_gpu",
        "label": "Custom GPU",
        "target_hardware": "Custom",
        "model": "qwen2.5:3b",
        "approx_memory": "Custom",
        "num_ctx": 3072,
        "top_k": 4,
        "vision": True,
    }
    profile_path.write_text(json.dumps(saved_profile), encoding="utf-8")
    original_contents = profile_path.read_bytes()

    with _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path) as mocks:
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)

    assert not at.exception
    mocks.urlopen.assert_not_called()
    mocks.check_status.assert_called_once()
    mocks.embedder_cls.assert_called_once()
    store = at.session_state["vector_store"]
    assert store.data_dir == data_dir
    assert isinstance(store.embedder, FakeEmbedder)
    preset_boxes = [sb for sb in at.sidebar.selectbox if sb.label == "Performance preset"]
    assert len(preset_boxes) == 1
    assert "Custom GPU" in preset_boxes[0].options
    assert preset_boxes[0].value == "custom_gpu"
    assert preset_boxes[0].options[preset_boxes[0].index] == "Custom GPU"
    assert profile_path.read_bytes() == original_contents


def test_app_visual_citation_highlighter_preview_and_page_navigation(tmp_path: Path) -> None:
    from conftest import FakeEmbedder, make_pdf
    from streamlit.testing.v1 import AppTest

    from local_pdf_rag.store import VectorStore

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    # Use text-only minimum preset (vision=False) to verify preview works on all presets.
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        [
            "Page one introduces kinematics.",
            "Linear momentum equals mass times velocity in closed systems.",
            "Page three discusses conservation of energy.",
        ],
    )
    seed_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    seed_store.add_pdf(pdf_path, enable_ocr=False)

    with _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path):
        at = AppTest.from_file(str(ROOT_DIR / "app.py"))
        at.session_state["chat_history"] = [
            {
                "question": "What is linear momentum?",
                "answer": "Linear momentum equals mass times velocity [notes.pdf, p. 2].",
                "found": True,
                "citations": ["notes.pdf, p. 2"],
                "unverified_citations": [],
                "used_vision": False,
                "inspected_pages": [],
                "sources": [
                    {
                        "source": "notes.pdf",
                        "page": 2,
                        "text": "Linear momentum equals mass times velocity in closed systems.",
                        "thumb": None,
                    }
                ],
            }
        ]
        at.run(timeout=15)
        assert not at.exception
        assert "active_page_preview" not in at.session_state
        assert len(at.image) == 0

        # Open highlighted preview on demand for cited page 2.
        open_btn = at.button(key="preview_open::0::1")
        open_btn.click().run(timeout=15)
        assert not at.exception
        preview_state = at.session_state["active_page_preview"]
        assert preview_state["current_page"] == 2
        assert all(not isinstance(val, bytes) for val in preview_state.values())
        assert len(at.image) == 1
        assert any("Highlighted" in cap.value and "p. 2" in cap.value for cap in at.caption)
        assert any("Page 2 of 3" in md.value for md in at.markdown)
        assert not at.button(key="preview_prev::0::1").disabled
        assert not at.button(key="preview_next::0::1").disabled

        # Navigate backward to p. 1 (lower bound disables Prev).
        at.button(key="preview_prev::0::1").click().run(timeout=15)
        assert not at.exception
        assert at.session_state["active_page_preview"]["current_page"] == 1
        assert any("Page 1 of 3" in md.value for md in at.markdown)
        assert at.button(key="preview_prev::0::1").disabled
        assert not at.button(key="preview_next::0::1").disabled

        # Navigate forward to p. 2, then p. 3 (upper bound disables Next).
        at.button(key="preview_next::0::1").click().run(timeout=15)
        assert not at.exception
        assert at.session_state["active_page_preview"]["current_page"] == 2

        at.button(key="preview_next::0::1").click().run(timeout=15)
        assert not at.exception
        assert at.session_state["active_page_preview"]["current_page"] == 3
        assert any("Page 3 of 3" in md.value for md in at.markdown)
        assert not at.button(key="preview_prev::0::1").disabled
        assert at.button(key="preview_next::0::1").disabled

        # Close preview cleanly.
        at.button(key="preview_close::0::1").click().run(timeout=15)
        assert not at.exception
        assert "active_page_preview" not in at.session_state
        assert len(at.image) == 0


def test_app_dynamic_ollama_model_picker_and_reasoning_expander(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    import local_pdf_rag.llm as rag_llm

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    def fake_model_info(self, model, **kwargs):
        if model == "qwen3-vl:8b":
            return rag_llm.ModelInfo(
                model=model,
                vision=True,
                thinking=True,
                context_length=65536,
            )
        return rag_llm.ModelInfo(model=model, vision=False, thinking=False, context_length=2048)

    with (
        _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path) as mocks,
        patch.object(rag_llm.OllamaClient, "get_model_info", fake_model_info),
    ):
        mocks.check_status.return_value = rag_llm.OllamaStatus(
            running=True,
            models=["qwen2.5:1.5b", "qwen3-vl:8b"],
        )
        at = AppTest.from_file(str(ROOT_DIR / "app.py"))
        at.session_state["chat_history"] = [
            {
                "question": "Explain V = IR",
                "answer": "Voltage equals current times resistance [notes.pdf, p. 1].",
                "found": True,
                "citations": ["notes.pdf, p. 1"],
                "unverified_citations": [],
                "used_vision": False,
                "reasoning": "Check Ohms law definition on page 1.",
                "inspected_pages": [],
                "sources": [],
            }
        ]
        at.run(timeout=15)
        assert not at.exception
        # Reasoning block renders in collapsed expander.
        assert any("Check Ohms law definition" in md.value for md in at.markdown)

        # Pick locally installed Vision + Thinking model from /api/tags.
        model_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Ollama model")
        assert "qwen3-vl:8b" in model_box.options
        model_box.select("qwen3-vl:8b").run(timeout=15)
        assert not at.exception

        saved = json.loads(profile_path.read_text(encoding="utf-8"))
        assert saved["tier"] == "minimum"
        assert saved["custom_model"] == "qwen3-vl:8b"
        assert saved["model"] == "qwen3-vl:8b"
        assert saved["vision"] is True
        # Context stays bounded by hardware preset (2048), not raw 65536.
        assert saved["num_ctx"] == 2048

        vision_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Vision page reading")
        assert vision_box.disabled is False
        reasoning_box = next(cb for cb in at.sidebar.checkbox if cb.label == "Show reasoning")
        assert reasoning_box.disabled is False
        assert reasoning_box.value is False


def test_app_reupload_unchanged_pdf_flashes_info_not_no_text_warning(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from conftest import FakeEmbedder, make_pdf
    from streamlit.testing.v1 import AppTest

    from local_pdf_rag.store import VectorStore

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Force equals mass times acceleration."])
    seed_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    seed_store.add_pdf(pdf_path, enable_ocr=False)

    fake_upload = SimpleNamespace(name="notes.pdf", getvalue=lambda: pdf_path.read_bytes())
    clicked_add = False

    def _fake_button(label: str, **kw) -> bool:
        nonlocal clicked_add
        if label == "Add to library" and not clicked_add:
            clicked_add = True
            return True
        return False

    with (
        _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path),
        patch("streamlit.file_uploader", return_value=[fake_upload]),
        patch("streamlit.button", side_effect=_fake_button),
    ):
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)

    assert not at.exception
    assert any("already indexed (unchanged)" in info.value for info in at.info)
    assert not any("had no readable text" in warn.value for warn in at.warning)


def test_app_custom_text_model_does_not_inherit_preset_vision(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from streamlit.testing.v1 import AppTest

    import local_pdf_rag.llm as rag_llm

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    # Recommended preset defaults to Vision-enabled gemma3:4b (num_ctx=4096).
    profile_path.write_text(json.dumps({"tier": "recommended"}), encoding="utf-8")

    def _fake_urlopen(self, request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        model = body.get("model", "")
        # Simulate an older Ollama /api/show payload without a `capabilities` field.
        if model == "llama3.2:3b":
            payload = {"details": {"families": ["llama"]}}
        elif model == "qwen2.5:1.5b":
            payload = {"details": {"families": ["qwen2"]}}
        else:
            payload = {"details": {"families": ["gemma3", "clip"]}}
        resp = MagicMock()
        resp.read.return_value = json.dumps(payload).encode("utf-8")
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    with (
        _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path) as mocks,
        patch.object(rag_llm.OllamaClient, "_urlopen", _fake_urlopen),
    ):
        mocks.check_status.return_value = rag_llm.OllamaStatus(
            running=True,
            models=["gemma3:4b", "llama3.2:3b", "qwen2.5:1.5b"],
        )
        at = AppTest.from_file(str(ROOT_DIR / "app.py")).run(timeout=15)
        assert not at.exception

        model_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Ollama model")
        model_box.select("llama3.2:3b").run(timeout=15)
        assert not at.exception

        saved = json.loads(profile_path.read_text(encoding="utf-8"))
        assert saved["tier"] == "recommended"
        assert saved["custom_model"] == "llama3.2:3b"
        assert saved["vision"] is False
        vision_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Vision page reading")
        assert vision_box.disabled is True

        # Built-in text-only model keeps its own profiles.json defaults instead of recommended's.
        model_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Ollama model")
        model_box.select("qwen2.5:1.5b").run(timeout=15)
        assert not at.exception

        saved_qwen = json.loads(profile_path.read_text(encoding="utf-8"))
        assert saved_qwen["custom_model"] == "qwen2.5:1.5b"
        assert saved_qwen["vision"] is False
        assert saved_qwen["num_ctx"] == 2048


def test_app_caches_exports_and_page_previews_across_reruns(tmp_path: Path) -> None:
    from conftest import FakeEmbedder, make_pdf
    from streamlit.testing.v1 import AppTest

    import local_pdf_rag.grounding as rag_grounding
    import local_pdf_rag.vision as rag_vision
    from local_pdf_rag.store import VectorStore

    data_dir = tmp_path / "store"
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text(json.dumps({"tier": "minimum"}), encoding="utf-8")

    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        [
            "Page one introduces kinematics.",
            "Linear momentum equals mass times velocity in closed systems.",
        ],
    )
    seed_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    seed_store.add_pdf(pdf_path, enable_ocr=False)

    with (
        _isolated_apptest_env(data_dir=data_dir, profile_path=profile_path),
        patch.object(
            rag_grounding,
            "build_html_evidence_report",
            wraps=rag_grounding.build_html_evidence_report,
        ) as mock_html_report,
        patch.object(
            rag_vision,
            "render_highlighted_page",
            wraps=rag_vision.render_highlighted_page,
        ) as mock_render_page,
    ):
        at = AppTest.from_file(str(ROOT_DIR / "app.py"))
        at.session_state["chat_history"] = [
            {
                "question": "What is linear momentum?",
                "answer": "Linear momentum equals mass times velocity [notes.pdf, p. 2].",
                "found": True,
                "citations": ["notes.pdf, p. 2"],
                "unverified_citations": [],
                "used_vision": False,
                "inspected_pages": [],
                "sources": [
                    {
                        "source": "notes.pdf",
                        "page": 2,
                        "text": "Linear momentum equals mass times velocity in closed systems.",
                        "thumb": None,
                    }
                ],
            }
        ]
        at.run(timeout=15)
        assert not at.exception
        assert mock_html_report.call_count == 1
        assert mock_render_page.call_count == 0

        # Open preview: renders p. 2 once, reuses cached HTML export.
        at.button(key="preview_open::0::1").click().run(timeout=15)
        assert not at.exception
        assert mock_html_report.call_count == 1
        assert mock_render_page.call_count == 1

        # Unrelated sidebar toggle: reuses both cached HTML export and cached p. 2 preview.
        ocr_cb = next(cb for cb in at.sidebar.checkbox if "OCR" in cb.label)
        ocr_cb.set_value(False).run(timeout=15)
        assert not at.exception
        assert mock_html_report.call_count == 1
        assert mock_render_page.call_count == 1

        # Navigate Prev to p. 1 (renders p. 1 once), then Next back to p. 2 (cache hit).
        at.button(key="preview_prev::0::1").click().run(timeout=15)
        assert not at.exception
        assert mock_render_page.call_count == 2
        at.button(key="preview_next::0::1").click().run(timeout=15)
        assert not at.exception
        assert mock_render_page.call_count == 2
        assert mock_html_report.call_count == 1

        # Mutating chat_history invalidates the export cache cleanly.
        at.session_state["chat_history"] = [
            *at.session_state["chat_history"],
            {
                "question": "Follow up?",
                "answer": "Page one introduces kinematics [notes.pdf, p. 1].",
                "found": True,
                "citations": ["notes.pdf, p. 1"],
                "unverified_citations": [],
                "used_vision": False,
                "inspected_pages": [],
                "sources": [
                    {
                        "source": "notes.pdf",
                        "page": 1,
                        "text": "Page one introduces kinematics.",
                        "thumb": None,
                    }
                ],
            },
        ]
        at.run(timeout=15)
        assert not at.exception
        assert mock_html_report.call_count == 2
