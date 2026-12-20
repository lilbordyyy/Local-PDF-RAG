"""Offline tests for CLI commands using FakeEmbedder."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from conftest import FakeEmbedder, make_pdf

from local_pdf_rag import cli
from local_pdf_rag.store import VectorStore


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
