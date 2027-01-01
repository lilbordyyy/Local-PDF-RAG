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


def test_build_html_report_multi_chunk_same_page_highlights_only_matched_chunk() -> None:
    import re

    chunk_zero = (
        "Introduction to classical thermodynamics and ideal gas assumptions in closed containers "
        "with constant volume and temperature."
    )
    chunk_one = (
        "Before the derivation, recall that linear momentum equals mass times velocity in "
        "isolated mechanical systems without external impulses."
    )
    session = {
        "title": "Same Page Multi Chunk",
        "active_sources": ["Physics.pdf"],
        "turns": [
            {
                "question": "What is linear momentum?",
                "answer": "Linear momentum equals mass times velocity [Physics.pdf, p. 2].",
                "sources": [
                    {"source": "Physics.pdf", "page": 2, "text": chunk_zero},
                    {"source": "Physics.pdf", "page": 2, "text": chunk_one},
                ],
            }
        ],
    }

    report = build_html_evidence_report(session)
    marks = re.findall(r'<mark[^>]*id="([^"]+)"[^>]*>(.*?)</mark>', report, flags=re.DOTALL)
    assert len(marks) == 1
    span_id, highlighted_text = marks[0]
    assert highlighted_text.lower() == "linear momentum equals mass times velocity"
    # Verify chunk_zero was not sliced with chunk_one's offsets.
    assert chunk_zero in report
    assert f'data-jump-id="{span_id}"' in report


def test_ground_answer_matches_stem_only_pdf_citations() -> None:
    sources = [
        {
            "source": "Physics_Ch4.pdf",
            "page": 2,
            "text": "Ohms law states voltage equals current times resistance.",
        }
    ]
    answer = "Voltage equals current times resistance [Physics_Ch4, p. 2]."

    spans = ground_answer(answer, sources)
    assert len(spans) == 1
    assert spans[0].status == "exact"
    assert spans[0].source == "Physics_Ch4.pdf"
    assert spans[0].page == 2

    report = build_html_evidence_report(
        {
            "title": "Stem Citation",
            "turns": [{"question": "Q?", "answer": answer, "sources": sources}],
        }
    )
    assert "Exact: 1" in report
    assert "Ungrounded: 0" in report
    assert 'class="hl-exact"' in report


def test_build_html_report_overlapping_claims_resolve_to_live_mark_targets() -> None:
    import re

    source_text = (
        "Newton second law states that net force equals mass times acceleration "
        "in the direction of the applied force."
    )
    session = {
        "title": "Overlapping Claims",
        "turns": [
            {
                "question": "Explain Newton second law",
                "answer": (
                    "Newton second law states that net force equals mass times acceleration "
                    "[Mechanics.pdf, p. 1].\n"
                    "- Net force equals mass times acceleration [Mechanics.pdf, p. 1]."
                ),
                "sources": [{"source": "Mechanics.pdf", "page": 1, "text": source_text}],
            }
        ],
    }

    report = build_html_evidence_report(session)
    jump_ids = re.findall(r'data-jump-id="([^"]+)"', report)
    mark_ids = set(re.findall(r'data-span-id="([^"]+)"', report))
    assert len(jump_ids) == 2
    assert mark_ids
    assert all(jid in mark_ids for jid in jump_ids)


def test_ground_answer_keeps_post_period_citations_attached_to_preceding_sentence() -> None:
    sources = [
        {
            "source": "Physics.pdf",
            "page": 1,
            "text": "Force equals mass times acceleration in inertial frames.",
        },
        {
            "source": "Physics.pdf",
            "page": 2,
            "text": "Total mechanical energy is conserved in isolated systems.",
        },
    ]
    answer = (
        "Force equals mass times acceleration. [Physics.pdf, p. 1] "
        "Total mechanical energy is conserved. [Physics.pdf, p. 2]"
    )

    spans = ground_answer(answer, sources)
    by_page = {sp.page: sp for sp in spans}
    assert set(by_page) == {1, 2}
    assert by_page[1].status == "exact"
    assert "acceleration" in by_page[1].matched_text.lower()
    assert by_page[2].status == "exact"
    assert "conserved" in by_page[2].matched_text.lower()


def test_align_claim_handles_unicode_and_math_symbols() -> None:
    source_text = "Ampère's circuital law relates magnetic field to current with Δx ≤ σ."
    claim = "Ampère's circuital law relates magnetic field to current with Δx ≤ σ."
    start, end, matched, status, score = align_claim_to_text(claim, source_text)
    assert status == "exact"
    assert score == 1.0
    assert source_text[start:end] == matched
    assert "Ampère" in matched and "σ" in matched


@patch("local_pdf_rag.store.FastEmbedEmbedder", FakeEmbedder)
def test_cli_ask_skips_grounding_when_not_json_or_html(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "Physics_Ch4.pdf",
        ["Ohms law states voltage equals current times resistance (V = IR)."],
    )
    data_dir = str(tmp_path / "store")
    assert cli.main(["index", "--no-ocr", str(pdf_path), "--data-dir", data_dir]) == 0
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
        patch(
            "local_pdf_rag.grounding.ground_answer",
            side_effect=AssertionError("ground_answer should not run without --json"),
        ),
    ):
        rc = cli.main(
            ["ask", "What is Ohms law?", "--model", "qwen2.5:3b", "--data-dir", data_dir]
        )
        assert rc == 0


def test_grounding_and_llm_imports_skip_heavy_runtime_modules() -> None:
    import subprocess
    import sys

    code = (
        "import sys, local_pdf_rag.grounding, local_pdf_rag.llm; "
        "heavy = [m for m in ('faiss', 'numpy', 'pymupdf', 'pymupdf4llm') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_ground_answer_multi_claim_same_page_exact_fuzzy_and_disjoint() -> None:
    sources = [
        {
            "source": "Physics.pdf",
            "page": 3,
            "text": "Linear momentum equals mass times velocity in isolated mechanical systems.",
        },
        {
            "source": "Physics.pdf",
            "page": 3,
            "text": (
                "The work-energy theorem states that net work done on a rigid body "
                "equals the change in its kinetic energy."
            ),
        },
    ]
    answer = (
        "Linear momentum equals mass times velocity [Physics.pdf, p. 3].\n"
        "- Net work done on a rigid body equals change in kinetic energy [Physics.pdf, p. 3].\n"
        "- Quantum gravity replaces general relativity inside black holes [Physics.pdf, p. 3]."
    )

    spans = ground_answer(answer, sources)
    assert len(spans) == 3
    assert spans[0].status == "exact"
    assert spans[0].source_index == 0
    assert spans[1].status == "fuzzy"
    assert spans[1].source_index == 1
    assert spans[1].score >= 0.55
    assert spans[2].status == "ungrounded"
    assert spans[2].score == 0.0
    assert spans[2].source_index == -1


def test_ground_answer_ignores_malformed_sources_and_unparseable_citations() -> None:
    sources = [
        {"page": 1, "text": "This entry has no source name."},
        {"source": "Physics.pdf", "text": "This entry has no page number."},
        {"source": "Physics.pdf", "page": "one", "text": "This entry has a non-numeric page."},
        object(),
        {
            "source": "Physics.pdf",
            "page": 1,
            "text": "Linear momentum equals mass times velocity in isolated systems.",
        },
    ]
    answer = (
        "Linear momentum equals mass times velocity [Physics.pdf, p. 1].\n"
        "Another statement [Physics.pdf, page one]."
    )

    spans = ground_answer(answer, sources)
    assert len(spans) == 1
    assert spans[0].status == "exact"
    assert spans[0].source == "Physics.pdf"
    assert spans[0].page == 1
    assert spans[0].source_index == 4


def test_ground_answer_deduplicates_repeated_claim_source_page() -> None:
    sources = [
        {
            "source": "Physics.pdf",
            "page": 2,
            "text": "Ohms law states voltage equals current times resistance.",
        }
    ]
    answer = (
        "- Ohms law states voltage equals current times resistance [Physics.pdf, p. 2]\n"
        "- \"Ohms law states voltage equals current times resistance\" [Physics.pdf, p. 2]"
    )

    spans = ground_answer(answer, sources)
    assert len(spans) == 1
    assert spans[0].status == "exact"
    assert spans[0].source_index == 0


def test_ground_answer_reports_ungrounded_for_missing_source_page() -> None:
    sources = [
        {
            "source": "Physics.pdf",
            "page": 1,
            "text": "Linear momentum equals mass times velocity in isolated systems.",
        }
    ]
    answer = "Linear momentum equals mass times velocity [Physics.pdf, p. 9]."

    spans = ground_answer(answer, sources)
    assert len(spans) == 1
    assert spans[0].status == "ungrounded"
    assert spans[0].score == 0.0
    assert spans[0].source == "Physics.pdf"
    assert spans[0].page == 9
    assert (spans[0].start, spans[0].end, spans[0].matched_text) == (-1, -1, "")
    assert spans[0].source_index == -1


def test_grounding_helpers_clean_bullets_quotes_and_bracketed_citations() -> None:
    from local_pdf_rag.grounding import (
        _clean_claim,
        _parse_normalized_citation,
        _split_claim_segments,
    )

    assert _clean_claim('  - "Momentum equals mass times velocity" [a.pdf, p. 1]  ') == (
        "Momentum equals mass times velocity"
    )
    assert _parse_normalized_citation("a.pdf, p. 12") == ("a.pdf", 12)
    assert _parse_normalized_citation("a.pdf, p. twelve") is None
    assert _parse_normalized_citation("a.pdf") is None
    assert _split_claim_segments(
        "First claim. [a.pdf, p. 1] Second claim.\n\n- Bullet claim [a.pdf, p. 2]"
    ) == [
        "First claim. [a.pdf, p. 1]",
        "Second claim.",
        "- Bullet claim [a.pdf, p. 2]",
    ]
