"""Offline tests for CLI commands using FakeEmbedder."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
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


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_unicode_filename_and_queries(tmp_path: Path, capsys) -> None:
    import pymupdf

    pdf_path = tmp_path / "資料-résumé.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "A synthetic café example.")
        doc.save(pdf_path)

    # Keep a second document indexed so deletion cannot hide stale search hits
    # behind the empty-library shortcut.
    control = make_pdf(tmp_path / "control.pdf", ["A synthetic compass example."])
    data_dir = str(tmp_path / "store")
    for path in (pdf_path, control):
        assert cli.main(["index", str(path), "--no-ocr", "--data-dir", data_dir]) == 0
        assert f"Indexed {path.name}: 1 chunk(s)" in capsys.readouterr().out

    assert cli.main(["list", "--data-dir", data_dir]) == 0
    assert f"- {pdf_path.name} (1 page(s), 1 chunk(s))" in capsys.readouterr().out

    def query(term: str) -> dict:
        # Disable only semantic retrieval; the hybrid CLI must use real SQLite FTS5.
        with patch.object(VectorStore, "search", return_value=[]):
            assert cli.main(
                ["query", term, "--mode", "hybrid", "--json", "--data-dir", data_dir]
            ) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["query"] == term
        return payload

    # CJK in the filename and accented text in the actual PDF are both searchable.
    for term in ("資料", "café"):
        payload = query(term)
        assert payload["count"] == 1
        result = payload["results"][0]
        assert result["source"] == pdf_path.name
        assert result["citation"] == f"[{pdf_path.name}, p. 1]"
        assert "café" in result["text"]

    assert query("不存在")["count"] == 0

    assert cli.main(["delete", pdf_path.name, "--data-dir", data_dir]) == 0
    assert capsys.readouterr().out.strip() == f"Deleted {pdf_path.name} from library."
    assert cli.main(["list", "--data-dir", data_dir]) == 0
    assert capsys.readouterr().out.strip() == "- control.pdf (1 page(s), 1 chunk(s))"

    for term in ("資料", "café"):
        assert query(term)["results"] == []
    assert [r["source"] for r in query("compass")["results"]] == [control.name]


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


def test_cli_index_accepts_page_range_and_rejects_invalid_range(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "pages.pdf",
        ["Page one.", "Page two.", "Page three."],
    )
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with patch.object(VectorStore, "__init__", fake_init):
        assert cli.main(
            ["index", str(pdf_path), "--pages", "2-3", "--no-ocr", "--data-dir", data_dir]
        ) == 0
        output = capsys.readouterr().out
        assert "Indexed pages.pdf: 2 chunk(s)" in output

        assert cli.main(
            ["index", str(pdf_path), "--pages", "bad", "--no-ocr", "--data-dir", data_dir]
        ) == 1
        assert "Error: Invalid page range" in capsys.readouterr().out

    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert sorted(chunk.page for chunk in store.chunks) == [2, 3]


def test_cli_index_merges_multiple_page_ranges_without_force(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "book.pdf",
        ["Page one.", "Page two.", "Page three.", "Page four."],
    )
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with patch.object(VectorStore, "__init__", fake_init):
        assert (
            cli.main(
                ["index", str(pdf_path), "--pages", "1-2", "--no-ocr", "--data-dir", data_dir]
            )
            == 0
        )
        assert "Indexed book.pdf: 2 chunk(s)" in capsys.readouterr().out

        assert (
            cli.main(
                ["index", str(pdf_path), "--pages", "3-4", "--no-ocr", "--data-dir", data_dir]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "merging pages 3-4" in out
        assert "Skipped" not in out

    store = VectorStore(data_dir=data_dir, embedder=FakeEmbedder())
    assert sorted(chunk.page for chunk in store.chunks) == [1, 2, 3, 4]


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_query_json_output(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Force equals mass times acceleration."])
    data_dir = str(tmp_path / "store")
    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    capsys.readouterr()

    assert cli.main(["query", "mass acceleration", "--json", "--data-dir", data_dir]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "mass acceleration"
    assert payload["count"] == 1
    assert payload["results"][0]["citation"] == "[notes.pdf, p. 1]"


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_ask_json_and_streaming_output(tmp_path: Path, capsys) -> None:
    from local_pdf_rag.llm import AnswerResult, ModelInfo

    pdf_path = make_pdf(
        tmp_path / "Physics_Ch4.pdf",
        ["Ohms law states voltage equals current times resistance (V = IR)."],
    )
    data_dir = str(tmp_path / "store")
    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    capsys.readouterr()

    captured_calls: list[dict] = []

    def fake_answer(self, *, question, results, model, num_ctx, on_token=None, think=None, **kw):
        captured_calls.append({"model": model, "num_ctx": num_ctx, "think": think})
        text = "Voltage equals resistance times current [Physics_Ch4.pdf, p. 1]."
        if on_token is not None:
            on_token(text)
        return AnswerResult(
            answer=text,
            found=True,
            model=model,
            citations=["Physics_Ch4.pdf, p. 1"],
            unverified_citations=(),
            used_vision=False,
            reasoning="Compare voltage and resistance.",
            sources=results,
        )

    with (
        patch.object(
            cli.OllamaClient,
            "check_status",
            return_value=SimpleNamespace(running=True, models=["qwen3:latest"], error=None),
        ),
        patch.object(
            cli.OllamaClient,
            "get_model_info",
            return_value=ModelInfo(
                model="qwen3:latest",
                vision=False,
                thinking=True,
                context_length=131072,
            ),
        ),
        patch.object(cli.OllamaClient, "answer", fake_answer),
    ):
        assert (
            cli.main(
                [
                    "ask",
                    "What is Ohms law?",
                    "--model",
                    "qwen3:latest",
                    "--json",
                    "--data-dir",
                    data_dir,
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["answer"].startswith("Voltage equals")
        assert payload["citations"] == ["Physics_Ch4.pdf, p. 1"]
        assert payload["reasoning"] == "Compare voltage and resistance."
        # Context length must be capped to hardware profile budget, not raw 131072.
        assert captured_calls[0]["num_ctx"] <= 8192
        assert captured_calls[0]["think"] is False

        assert (
            cli.main(
                [
                    "ask",
                    "What is Ohms law?",
                    "--model",
                    "qwen3:latest",
                    "--think",
                    "--data-dir",
                    data_dir,
                ]
            )
            == 0
        )
        streamed_out = capsys.readouterr().out
        assert "Voltage equals resistance times current" in streamed_out
        assert "Citations: [Physics_Ch4.pdf, p. 1]" in streamed_out
        assert "Reasoning:" in streamed_out
        assert captured_calls[1]["think"] is True


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_chat_repl_expands_followups_and_handles_clear_and_eof(tmp_path: Path, capsys) -> None:
    from local_pdf_rag.llm import AnswerResult, ModelInfo

    pdf_path = make_pdf(
        tmp_path / "mechanics.pdf",
        ["Linear momentum equals mass times velocity (p = m * v)."],
    )
    data_dir = str(tmp_path / "store")
    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    capsys.readouterr()

    seen_histories: list[object] = []

    def fake_answer(self, *, question, results, model, history=None, on_token=None, **kw):
        seen_histories.append(list(history) if history else [])
        reply = f"Answer for {question} [mechanics.pdf, p. 1]."
        if on_token is not None:
            on_token(reply)
        return AnswerResult(
            answer=reply,
            found=True,
            model=model,
            citations=["mechanics.pdf, p. 1"],
            sources=results,
        )

    inputs = iter(["What is momentum?", "What is its formula?", "/clear", "quit"])
    with (
        patch.object(
            cli.OllamaClient,
            "check_status",
            return_value=SimpleNamespace(running=True, models=["gemma3:4b"], error=None),
        ),
        patch.object(
            cli.OllamaClient,
            "get_model_info",
            return_value=ModelInfo(model="gemma3:4b", vision=True, thinking=False),
        ),
        patch.object(cli.OllamaClient, "answer", fake_answer),
        patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
    ):
        assert cli.main(["chat", "--model", "gemma3:4b", "--data-dir", data_dir]) == 0

    out = capsys.readouterr().out
    assert "Cleared conversation history." in out
    assert seen_histories[0] == []
    assert len(seen_histories[1]) == 1
    assert seen_histories[1][0][0] == "What is momentum?"
