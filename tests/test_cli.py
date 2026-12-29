"""Offline tests for CLI commands using FakeEmbedder."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from conftest import FakeEmbedder, make_pdf

from local_pdf_rag import cli
from local_pdf_rag.store import EmbeddingModelMismatchError, VectorStore


def test_cli_index_list_query_delete(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "mechanics.PDF",
        ["Momentum equals mass times velocity in closed systems."],
    )
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with patch.object(VectorStore, "__init__", fake_init):
        assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
        assert "Indexed mechanics.PDF" in capsys.readouterr().out

        assert cli.main(["list", "--data-dir", data_dir]) == 0
        assert "mechanics.PDF" in capsys.readouterr().out

        assert (
            cli.main(["query", "mass velocity", "--mode", "hybrid", "--data-dir", data_dir]) == 0
        )
        assert "[mechanics.PDF, p. 1]" in capsys.readouterr().out

        assert cli.main(["delete", "mechanics.PDF", "--data-dir", data_dir]) == 0
        assert "Deleted mechanics.PDF" in capsys.readouterr().out


def test_cli_query_with_rerank_flag(tmp_path: Path, capsys) -> None:
    class FakeReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [1.0 for _ in texts]

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Force equals mass times acceleration."])
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with (
        patch.object(VectorStore, "__init__", fake_init),
        patch.object(cli, "CrossEncoderReranker", FakeReranker),
    ):
        assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
        assert (
            cli.main(
                ["query", "force", "--rerank", "--data-dir", data_dir]
            )
            == 0
        )
        assert "[notes.pdf, p. 1]" in capsys.readouterr().out


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_empty_library(tmp_path: Path, capsys) -> None:
    data_dir = str(tmp_path / "store")

    assert cli.main(["list", "--data-dir", data_dir]) == 0
    assert capsys.readouterr().out.strip() == "Library is empty."

    assert cli.main(["query", "momentum", "--data-dir", data_dir]) == 0
    assert capsys.readouterr().out.strip() == "No matching chunks found."


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_missing_pdf(tmp_path: Path, capsys) -> None:
    data_dir = str(tmp_path / "store")
    missing = tmp_path / "missing.pdf"

    assert cli.main(["index", str(missing), "--data-dir", data_dir]) == 1
    assert capsys.readouterr().out.strip() == f"Error: path not found: {missing}"

    assert cli.main(["delete", missing.name, "--data-dir", data_dir]) == 1
    assert capsys.readouterr().out.strip() == f"PDF not found in library: {missing.name}"


def test_cli_handles_embedding_model_mismatch_without_traceback(capsys) -> None:
    def raise_mismatch(**_kwargs):
        raise EmbeddingModelMismatchError("models differ")

    with patch.object(cli, "VectorStore", side_effect=raise_mismatch):
        assert cli.main(["list"]) == 1

    assert capsys.readouterr().out.strip() == "Error: models differ"


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_index_skips_unchanged_pdf_and_force_reindexes(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Momentum equals mass times velocity."])
    data_dir = str(tmp_path / "store")

    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    assert "Indexed notes.pdf: 1 chunk(s)" in capsys.readouterr().out

    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    out = capsys.readouterr().out
    assert "Skipped notes.pdf: unchanged" in out
    assert "Warning:" not in out

    assert cli.main(["index", str(pdf_path), "--force", "--data-dir", data_dir]) == 0
    out_force = capsys.readouterr().out
    assert "Indexed notes.pdf: 1 chunk(s)" in out_force
