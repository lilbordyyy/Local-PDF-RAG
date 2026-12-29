"""Offline unit tests for the optional local stdio MCP server."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag import cli, mcp_server
from local_pdf_rag.ingest import Chunk
from local_pdf_rag.mcp_server import (
    MCP_INSTALL_HINT,
    MissingMcpDependencyError,
    PdfLibraryMcpService,
    create_mcp_server,
    run_mcp_server,
)
from local_pdf_rag.store import EmbeddingModelMismatchError, VectorStore

HAS_MCP_EXTRA = importlib.util.find_spec("mcp") is not None


class _FakeReranker:
    """Deterministic reranker that boosts texts containing a target keyword."""

    def __init__(self, preferred_keyword: str) -> None:
        self.preferred_keyword = preferred_keyword.lower()

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [10.0 if self.preferred_keyword in text.lower() else 1.0 for text in texts]


class _FailingReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("offline model unavailable")


class _NoisyEmbedder(FakeEmbedder):
    """Embedder that prints to stdout to verify strict stdio stdout hygiene."""

    def embed(self, texts: list[str]):
        print("NOISY EMBEDDER STDOUT")
        return super().embed(texts)


def test_service_list_search_read_and_external_reload(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    pdf_a = make_pdf(
        tmp_path / "mechanics.pdf",
        [
            "Newton first law describes inertia in inertial frames.",
            "Linear momentum equals mass times velocity: p = m * v.",
        ],
    )
    pdf_b = make_pdf(
        tmp_path / "optics.pdf",
        ["Snell law relates refractive index and angle of incidence."],
    )

    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    store.add_pdf(pdf_a, enable_ocr=False)
    service = PdfLibraryMcpService(store, reranker=_FakeReranker("velocity"))

    listed = service.list_pdfs()
    assert listed["count"] == 1
    assert listed["pdfs"] == [
        {"source": "mechanics.pdf", "pages": 2, "chunks": 2, "has_pdf_file": True}
    ]

    # External process adds a second PDF; running service must reload automatically.
    external_store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    external_store.add_pdf(pdf_b, enable_ocr=False)

    reloaded = service.list_pdfs()
    assert [item["source"] for item in reloaded["pdfs"]] == ["mechanics.pdf", "optics.pdf"]

    # Hybrid search with citation formatting and source filter.
    search_res = service.search_pdfs(
        "mass velocity momentum",
        top_k=3,
        mode="hybrid",
        sources=["mechanics.pdf"],
        rerank=True,
    )
    assert search_res["mode"] == "hybrid"
    assert search_res["reranked"] is True
    assert search_res["count"] >= 1
    top_hit = search_res["results"][0]
    assert top_hit["citation"] == "[mechanics.pdf, p. 2]"
    assert top_hit["source"] == "mechanics.pdf"
    assert top_hit["page"] == 2
    assert "velocity" in top_hit["text"].lower()

    # Semantic search also works cleanly.
    semantic_res = service.search_pdfs("refractive index", top_k=2, mode="semantic", rerank=False)
    assert semantic_res["mode"] == "semantic"
    assert semantic_res["reranked"] is False
    assert semantic_res["results"][0]["citation"] == "[optics.pdf, p. 1]"

    # Read page text only and with rendered PNG image.
    page_text_only = service.read_pdf_page("mechanics.pdf", page=2, include_image=False)
    assert page_text_only.citation == "[mechanics.pdf, p. 2]"
    assert page_text_only.total_pages == 2
    assert "Linear momentum" in page_text_only.text
    assert page_text_only.png_bytes is None

    page_with_img = service.read_pdf_page(
        "mechanics.pdf",
        page=2,
        include_image=True,
        dpi=96,
        max_dim=640,
    )
    assert page_with_img.png_bytes is not None
    assert page_with_img.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # External deletion is reflected on reload.
    assert external_store.delete_pdf("optics.pdf") is True
    assert [item["source"] for item in service.list_pdfs()["pdfs"]] == ["mechanics.pdf"]
    with pytest.raises(ValueError, match="PDF not found in library"):
        service.read_pdf_page("optics.pdf", page=1)


def test_service_reranker_failure_falls_back_gracefully(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        [
            "Thermodynamics first law conserves energy.",
            "Thermodynamics second law increases entropy.",
        ],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    service = PdfLibraryMcpService(store, reranker=_FailingReranker())

    res = service.search_pdfs("thermodynamics energy", top_k=2, rerank=True)
    assert res["count"] == 2
    assert res["reranked"] is False
    assert "rerank_warning" in res


def test_read_pdf_page_falls_back_to_indexed_ocr_and_chunk_only_store(tmp_path: Path) -> None:
    # Scanned/image-only PDF where stored page has no text layer, but indexed chunks have OCR text.
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 150), color=(0, 0, 0))
    doc.save(str(scanned_pdf))
    doc.close()

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_chunks(
        "scanned.pdf",
        [Chunk("scanned.pdf::p1::c0", "scanned.pdf", 1, "Scanned OCR circuit diagram notes.")],
        source_pdf_path=scanned_pdf,
    )
    # Chunk-only document without a stored PDF copy under data/files/.
    store.add_chunks(
        "legacy.pdf",
        [Chunk("legacy.pdf::p1::c0", "legacy.pdf", 1, "Legacy indexed text chunk.")],
    )

    service = PdfLibraryMcpService(store)

    scanned_res = service.read_pdf_page("scanned.pdf", page=1, include_image=True)
    assert "Scanned OCR circuit diagram notes." in scanned_res.text
    assert scanned_res.png_bytes is not None
    assert scanned_res.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    legacy_res = service.read_pdf_page("legacy.pdf", page=1, include_image=False)
    assert legacy_res.text == "Legacy indexed text chunk."
    assert legacy_res.png_bytes is None
    with pytest.raises(ValueError, match="not available to render an image"):
        service.read_pdf_page("legacy.pdf", page=1, include_image=True)


def test_read_pdf_page_skips_full_chunks_table_scan(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        ["This page has plenty of selectable text so no SQLite chunk fallback is needed."],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    service = PdfLibraryMcpService(store)

    with patch.object(
        VectorStore,
        "chunks",
        property(lambda _self: (_ for _ in ()).throw(AssertionError("full scan called"))),
    ):
        res = service.read_pdf_page("notes.pdf", page=1, include_image=False)
    assert "selectable text" in res.text


def test_service_validates_inputs_and_blocks_path_traversal(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Only one page of physics notes."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    service = PdfLibraryMcpService(store)

    with pytest.raises(ValueError, match="query must not be empty"):
        service.search_pdfs("   ")
    with pytest.raises(ValueError, match="top_k"):
        service.search_pdfs("physics", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        service.search_pdfs("physics", top_k=True)
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        service.search_pdfs("physics", mode="bm25")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid source filename"):
        service.search_pdfs("physics", sources=["../secret.pdf"])

    for bad_source in (
        "",
        "   ",
        ".",
        "..",
        "../secret.pdf",
        r"..\secret.pdf",
        "/etc/passwd",
        r"C:\Windows\win.ini",
        "C:secret.pdf",
        "sub/notes.pdf",
        "bad\x00name.pdf",
    ):
        with pytest.raises(ValueError, match="Invalid source filename"):
            service.read_pdf_page(bad_source, page=1)

    with pytest.raises(ValueError, match="PDF not found in library"):
        service.read_pdf_page("unknown.pdf", page=1)
    with pytest.raises(ValueError, match="page must be an integer >= 1"):
        service.read_pdf_page("notes.pdf", page=0)
    with pytest.raises(ValueError, match="page must be an integer >= 1"):
        service.read_pdf_page("notes.pdf", page=True)
    with pytest.raises(ValueError, match="out of range"):
        service.read_pdf_page("notes.pdf", page=2)
    with pytest.raises(ValueError, match="dpi"):
        service.read_pdf_page("notes.pdf", page=1, dpi=9999)
    with pytest.raises(ValueError, match="max_dim"):
        service.read_pdf_page("notes.pdf", page=1, max_dim=10)

    # Tampered manifest safe_id escaping files_dir must be rejected by _safe_files_path.
    outside_pdf = make_pdf(tmp_path / "outside.pdf", ["Secret outside file."])
    assert outside_pdf.exists()
    store._manifest["escape.pdf"] = "../outside"
    with pytest.raises(ValueError, match="not available to render an image"):
        service.read_pdf_page("escape.pdf", page=1, include_image=True)


def test_validate_source_name_rejects_windows_drives_on_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Windows drive-relative filenames even when running on POSIX hosts."""
    monkeypatch.setattr(mcp_server, "Path", PurePosixPath)
    for bad_source in ("C:secret.pdf", "c:secret.pdf", "C:"):
        with pytest.raises(ValueError, match="Invalid source filename"):
            mcp_server._validate_source_name(bad_source)
    assert mcp_server._validate_source_name("notes.pdf") == "notes.pdf"


def test_service_strict_stdout_hygiene(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(tmp_path / "quiet.pdf", ["Silent stdio transport is required."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=_NoisyEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    capsys.readouterr()  # Clear noise from initial fixture setup.

    service = PdfLibraryMcpService(store)
    service.list_pdfs()
    service.search_pdfs("silent stdio", top_k=3)
    service.read_pdf_page("quiet.pdf", page=1, include_image=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "NOISY EMBEDDER STDOUT" in captured.err


def test_cli_mcp_missing_extra_prints_hint_to_stderr_and_exits_nonzero(capsys) -> None:
    with patch.object(
        mcp_server,
        "_import_mcp_sdk",
        side_effect=MissingMcpDependencyError(MCP_INSTALL_HINT),
    ):
        exit_code = cli.main(["mcp"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "uv sync --extra mcp" in captured.err


def test_cli_mcp_embedding_mismatch_goes_to_stderr(capsys) -> None:
    with patch.object(
        mcp_server,
        "run_mcp_server",
        side_effect=EmbeddingModelMismatchError("models differ"),
    ):
        exit_code = cli.main(["mcp", "--data-dir", "custom_data"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "models differ" in captured.err


def test_cli_mcp_passes_data_dir_and_runs_stdio_only(tmp_path: Path, capsys) -> None:
    fake_server = MagicMock()
    data_dir = str(tmp_path / "store")

    with patch.object(mcp_server, "create_mcp_server", return_value=fake_server) as mock_create:
        exit_code = cli.main(["mcp", "--data-dir", data_dir])

    assert exit_code == 0
    mock_create.assert_called_once_with(data_dir=data_dir)
    fake_server.run.assert_called_once_with(transport="stdio")
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(HAS_MCP_EXTRA, reason="Only runs when optional mcp extra is not installed")
def test_cli_mcp_without_optional_extra_installed_fails_cleanly(capsys) -> None:
    exit_code = cli.main(["mcp"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "uv sync --extra mcp" in captured.err


@pytest.mark.skipif(not HAS_MCP_EXTRA, reason="Requires optional mcp extra (`uv sync --extra mcp`)")
def test_create_mcp_server_registers_readonly_tools_and_returns_image(
    tmp_path: Path,
    capsys,
) -> None:
    pdf_path = make_pdf(
        tmp_path / "physics.pdf",
        [
            "Impulse equals change in momentum: J = F * dt = dp.",
            "Energy conservation holds in isolated systems.",
        ],
    )
    store = VectorStore(data_dir=tmp_path / "store", embedder=_NoisyEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    capsys.readouterr()

    server = create_mcp_server(store=store)

    async def _exercise() -> None:
        tools = await server.list_tools()
        tool_names = {tool.name for tool in tools}
        assert tool_names == {"list_pdfs", "search_pdfs", "read_pdf_page"}
        for tool in tools:
            if tool.annotations is not None:
                read_only = getattr(tool.annotations, "read_only_hint", None)
                if read_only is None:
                    read_only = getattr(tool.annotations, "readOnlyHint", None)
                assert read_only is True

        list_res = await server.call_tool("list_pdfs", {})
        list_text = list_res.content[0].text
        list_payload = json.loads(list_text)
        assert list_payload["count"] == 1
        assert list_payload["pdfs"][0]["source"] == "physics.pdf"

        search_res = await server.call_tool(
            "search_pdfs",
            {"query": "impulse momentum", "top_k": 2, "mode": "hybrid"},
        )
        search_payload = json.loads(search_res.content[0].text)
        assert search_payload["results"][0]["citation"] == "[physics.pdf, p. 1]"

        text_res = await server.call_tool(
            "read_pdf_page",
            {"source": "physics.pdf", "page": 1, "include_image": False},
        )
        assert len(text_res.content) == 1
        assert "[physics.pdf, p. 1]" in text_res.content[0].text
        assert "Impulse" in text_res.content[0].text

        img_res = await server.call_tool(
            "read_pdf_page",
            {"source": "physics.pdf", "page": 1, "include_image": True},
        )
        assert len(img_res.content) == 2
        assert img_res.content[1].type == "image"
        mime = getattr(img_res.content[1], "mime_type", None) or getattr(
            img_res.content[1], "mimeType", None
        )
        assert mime == "image/png"
        decoded = base64.b64decode(img_res.content[1].data)
        assert decoded.startswith(b"\x89PNG\r\n\x1a\n")

    asyncio.run(_exercise())
    captured = capsys.readouterr()
    assert captured.out == ""


def test_run_mcp_server_invokes_stdio_transport_only(tmp_path: Path) -> None:
    fake_server = MagicMock()
    with patch.object(mcp_server, "create_mcp_server", return_value=fake_server):
        run_mcp_server(data_dir=tmp_path)
    fake_server.run.assert_called_once_with(transport="stdio")


def test_service_concurrent_calls_preserve_stdout(tmp_path: Path, capsys) -> None:
    import sys
    from concurrent.futures import ThreadPoolExecutor

    pdf_path = make_pdf(tmp_path / "physics.pdf", ["Force equals mass times acceleration."])
    store = VectorStore(data_dir=tmp_path / "store", embedder=_NoisyEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    capsys.readouterr()

    service = PdfLibraryMcpService(store, reranker=_FakeReranker("acceleration"))
    orig_stdout = sys.stdout

    def worker(idx: int) -> None:
        if idx % 3 == 0:
            res = service.list_pdfs()
            assert res["count"] == 1
        elif idx % 3 == 1:
            res = service.search_pdfs("acceleration", top_k=2, rerank=True)
            assert res["count"] == 1
        else:
            res = service.read_pdf_page("physics.pdf", page=1)
            assert "acceleration" in res.text

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(18)))

    assert sys.stdout is orig_stdout
    assert capsys.readouterr().out == ""
