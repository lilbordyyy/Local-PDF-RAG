"""Offline tests for quote span grounding and HTML evidence report export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from conftest import FakeEmbedder, make_pdf

from local_pdf_rag import cli
from local_pdf_rag.grounding import (
    align_claim_to_text,
    build_html_evidence_report,
    ground_answer,
)
from local_pdf_rag.llm import AnswerResult, ModelInfo
from local_pdf_rag.store import Chunk, SearchResult


def test_align_claim_exact_case_and_whitespace_normalized() -> None:
    source_text = "In closed systems, Momentum   equals\nmass times velocity."
    claim = "- \"momentum equals mass times velocity\" [mechanics.pdf, p. 1]"
    start, end, matched, status, score = align_claim_to_text(claim, source_text)
    assert status == "exact"
    assert score == 1.0
    assert source_text[start:end] == matched
    assert "Momentum" in matched and "velocity" in matched


def test_align_claim_fuzzy_paraphrase() -> None:
    source_text = (
        "Newton's second law states that net force acting on an object "
        "equals mass multiplied by acceleration in the direction of motion."
    )
    claim = "The net force on an object equals mass times acceleration."
    start, end, matched, status, score = align_claim_to_text(claim, source_text)
    assert status == "fuzzy"
    assert score >= 0.55
    assert 0 <= start < end <= len(source_text)
    assert source_text[start:end] == matched


def test_align_claim_ungrounded_returns_none_span() -> None:
    source_text = "Photosynthesis converts light energy into chemical energy inside chloroplasts."
    claim = "Black holes emit Hawking radiation near the event horizon."
    start, end, matched, status, score = align_claim_to_text(claim, source_text)
    assert status == "ungrounded"
    assert (start, end) == (-1, -1)
    assert matched == ""
    assert score < 0.55


def test_align_claim_too_short_is_ungrounded() -> None:
    start, end, matched, status, score = align_claim_to_text("Yes.", "Yes, indeed it is.")
    assert status == "ungrounded"
    assert (start, end) == (-1, -1)
    assert matched == ""
    assert score == 0.0


def test_ground_answer_search_results_and_dicts_multi_citation() -> None:
    chunk_a = Chunk(
        chunk_id=1,
        source="Physics.pdf",
        page=2,
        text="Ohm's law states voltage equals current times resistance.",
    )
    sr_a = SearchResult(chunk=chunk_a, score=0.91)
    dict_b = {
        "source": "Chem.pdf",
        "page": 5,
        "text": "Catalysts lower the activation energy of chemical reactions.",
    }
    answer = (
        "Voltage equals current times resistance [Physics.pdf, p. 2].\n"
        "- Catalysts lower the activation energy [Chem.pdf, p. 5; Missing.pdf, p. 9]."
    )

    spans = ground_answer(answer, [sr_a, dict_b])
    by_src = {(sp.source, sp.page): sp for sp in spans}

    assert by_src[("Physics.pdf", 2)].status == "exact"
    assert by_src[("Chem.pdf", 5)].status == "exact"
    assert by_src[("Missing.pdf", 9)].status == "ungrounded"
    assert by_src[("Missing.pdf", 9)].score == 0.0


def test_build_html_evidence_report_highlights_controls_and_xss_safety() -> None:
    xss_text = (
        "Voltage equals current times resistance <script>alert(1)</script> "
        "<img src=x onerror=alert(2)> </script>."
    )
    session = {
        "title": "Test <script>evil()</script> Report",
        "active_sources": ["Notes<b>.pdf"],
        "turns": [
            {
                "question": "Explain <img src=x onerror=bad()>?",
                "answer": (
                    "Voltage equals current times resistance [Notes<b>.pdf, p. 1]. "
                    "Quantum gravity explains dark matter [Notes<b>.pdf, p. 1]."
                ),
                "sources": [
                    {
                        "source": "Notes<b>.pdf",
                        "page": 1,
                        "text": xss_text,
                    }
                ],
            }
        ],
    }

    report = build_html_evidence_report(session)
    assert "<!DOCTYPE html>" in report
    assert 'class="hl-exact"' in report
    assert 'id="prev-hl"' in report
    assert 'id="next-hl"' in report
    assert "Exact: 1" in report
    assert "Ungrounded: 1" in report
    # Zero unescaped user HTML tags
    assert "<script>alert(1)</script>" not in report
    assert "<script>evil()</script>" not in report
    assert "<img src=x onerror=alert(2)>" not in report
    assert "<img src=x onerror=bad()>" not in report
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report
    assert "Notes&lt;b&gt;.pdf" in report


def test_build_html_evidence_report_empty_turns() -> None:
    report = build_html_evidence_report({"title": "Empty", "turns": []})
    assert "No chat turns recorded in this report." in report
    assert 'class="hl-exact"' not in report


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_ask_json_and_html_out(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "Physics_Ch4.pdf",
        ["Ohms law states voltage equals current times resistance (V = IR)."],
    )
    data_dir = str(tmp_path / "store")
    html_out = tmp_path / "reports" / "evidence.html"

    assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
    capsys.readouterr()

    def fake_answer(self, *, question, results, model, num_ctx, on_token=None, think=None, **kw):
        text = "Voltage equals current times resistance [Physics_Ch4.pdf, p. 1]."
        if on_token is not None:
            on_token(text)
        return AnswerResult(
            answer=text,
            found=True,
            model=model,
            citations=["Physics_Ch4.pdf, p. 1"],
            unverified_citations=(),
            used_vision=False,
            reasoning="",
            sources=results,
        )

    with (
        patch.object(
            cli.OllamaClient,
            "check_status",
            return_value=SimpleNamespace(running=True, models=["qwen2.5:3b"], error=None),
        ),
        patch.object(
            cli.OllamaClient,
            "get_model_info",
            return_value=ModelInfo(
                model="qwen2.5:3b",
                vision=False,
                thinking=False,
                context_length=32768,
            ),
        ),
        patch.object(cli.OllamaClient, "answer", fake_answer),
    ):
        rc = cli.main(
            [
                "ask",
                "What is Ohms law?",
                "--model",
                "qwen2.5:3b",
                "--json",
                "--html-out",
                str(html_out),
                "--data-dir",
                data_dir,
            ]
        )
        assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert "grounded_spans" in payload
    assert len(payload["grounded_spans"]) == 1
    assert payload["grounded_spans"][0]["status"] == "exact"
    assert payload["grounded_spans"][0]["score"] == 1.0

    assert html_out.exists()
    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert 'class="hl-exact"' in html_text
