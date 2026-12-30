"""Zero-dependency quote span grounding and offline HTML evidence report export."""

from __future__ import annotations

import difflib
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from local_pdf_rag.llm import CITATION_PATTERN, extract_citations

SpanStatus = Literal["exact", "fuzzy", "ungrounded"]

_TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:'[^\W_]+)?|[ΔδσΩαβγθλμπρτφωΣΠ∫√±≈≠≤≥]"
)
_PDF_SUFFIX_PATTERN = re.compile(r"\.pdf$", re.IGNORECASE)
_LEADING_BULLET_PATTERN = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)])\s+")
_MAX_SOURCE_TOKENS = 400
_FUZZY_WINDOW_SLACK = 8
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
        "is", "are", "was", "were", "be", "been", "being", "as", "by",
        "at", "it", "its", "that", "this", "these", "those", "with", "from",
    }
)


@dataclass(frozen=True)
class GroundedSpan:
    """Alignment result mapping a cited claim to a character span in source text."""

    claim: str
    source: str
    page: int
    start: int
    end: int
    matched_text: str
    status: SpanStatus
    score: float
    source_index: int = -1


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Return lowercase alphanumeric tokens with exact (start, end) offsets in text."""
    return [
        (match.group(0).lower(), match.start(), match.end())
        for match in _TOKEN_PATTERN.finditer(text)
    ]


def _clean_claim(claim: str) -> str:
    """Strip inline citations, leading bullets, surrounding quotes, and extra whitespace."""
    cleaned = CITATION_PATTERN.sub("", str(claim))
    cleaned = _LEADING_BULLET_PATTERN.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" \t\r\n\"'\u201c\u201d\u2018\u2019")
    return cleaned


def _split_sentences_outside_brackets(line: str) -> list[str]:
    """Split a line on sentence-ending punctuation outside square brackets.

    Keeps post-period inline citations (e.g. 'Claim. [doc.pdf, p. 1] Next.')
    attached to the sentence they follow instead of attaching them to the next one.
    """
    parts: list[str] = []
    start = 0
    bracket_depth = 0
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch == "[":
            bracket_depth += 1
            i += 1
            continue
        if ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
            i += 1
            continue
        if bracket_depth == 0 and ch in ".!?" and i + 1 < n and line[i + 1].isspace():
            next_idx = i + 1
            while next_idx < n and line[next_idx].isspace():
                next_idx += 1
            if next_idx < n:
                if line[next_idx] == "[":
                    cite_end = next_idx
                    matched_cite = False
                    while cite_end < n:
                        match = CITATION_PATTERN.match(line, cite_end)
                        if match is None:
                            break
                        matched_cite = True
                        cite_end = match.end()
                        while cite_end < n and line[cite_end].isspace():
                            cite_end += 1
                    if matched_cite:
                        chunk = line[start:cite_end].strip()
                        if chunk:
                            parts.append(chunk)
                        start = cite_end
                        i = cite_end
                        continue
                if (
                    line[next_idx].isupper()
                    or line[next_idx].isdigit()
                    or line[next_idx] in "\"'\u201c\u2018([-"
                ):
                    chunk = line[start : i + 1].strip()
                    if chunk:
                        parts.append(chunk)
                    start = next_idx
                    i = next_idx
                    continue
        i += 1
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_claim_segments(answer: str) -> list[str]:
    """Split an answer into bullet lines and sentences for per-claim grounding."""
    segments: list[str] = []
    for raw_line in str(answer).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _LEADING_BULLET_PATTERN.match(line):
            segments.append(line)
            continue
        segments.extend(_split_sentences_outside_brackets(line))
    return segments


def _parse_normalized_citation(citation: str) -> tuple[str, int] | None:
    """Parse '<source>, p. <page>' produced by extract_citations()."""
    if ", p. " not in citation:
        return None
    source, page_str = citation.rsplit(", p. ", 1)
    source = source.strip()
    page_str = page_str.strip()
    if not source or not page_str.isdigit():
        return None
    return source, int(page_str)


def _normalize_source_entry(item: object) -> tuple[str, int, str] | None:
    """Extract (source, page, text) from a SearchResult or session dict."""
    if isinstance(item, dict):
        source = str(item.get("source") or "").strip()
        page_raw = item.get("page")
        text = str(item.get("text") or "")
        if not source or page_raw is None:
            return None
        try:
            page = int(page_raw)
        except (TypeError, ValueError):
            return None
        return source, page, text
    chunk = getattr(item, "chunk", None)
    if chunk is not None:
        source = str(getattr(chunk, "source", "") or "").strip()
        page_raw = getattr(chunk, "page", None)
        text = str(getattr(chunk, "text", "") or "")
        if not source or page_raw is None:
            return None
        try:
            page = int(page_raw)
        except (TypeError, ValueError):
            return None
        return source, page, text
    return None


def align_claim_to_text(
    claim: str,
    source_text: str,
    min_score: float = 0.55,
) -> tuple[int, int, str, SpanStatus, float]:
    """Align a claim to exact or fuzzy character offsets inside source_text."""
    cleaned_claim = _clean_claim(claim)
    claim_tokens = [tok for tok, _, _ in _tokenize_with_spans(cleaned_claim)]
    content_tokens = [tok for tok in claim_tokens if tok not in _STOPWORDS]
    if len(content_tokens) < 2 or not source_text:
        return (-1, -1, "", "ungrounded", 0.0)

    src_tokens = _tokenize_with_spans(source_text)
    if not src_tokens:
        return (-1, -1, "", "ungrounded", 0.0)

    src_words = [tok for tok, _, _ in src_tokens]
    claim_len = len(claim_tokens)

    # Exact case-insensitive whitespace-normalized token sequence pass.
    if claim_len <= len(src_words):
        first_tok = claim_tokens[0]
        last_idx = len(src_words) - claim_len + 1
        for i in range(last_idx):
            if src_words[i] == first_tok and src_words[i : i + claim_len] == claim_tokens:
                start = src_tokens[i][1]
                end = src_tokens[i + claim_len - 1][2]
                return (start, end, source_text[start:end], "exact", 1.0)

    # Bounded fuzzy sliding-window pass (inspired by langextract's resolver alignment).
    scan_limit = min(len(src_tokens), _MAX_SOURCE_TOKENS)
    claim_content_set = set(content_tokens)
    min_win = max(2, len(content_tokens) // 2)
    max_win = min(scan_limit, claim_len + _FUZZY_WINDOW_SLACK)

    best_score = 0.0
    best_span: tuple[int, int] = (-1, -1)

    if min_win <= scan_limit:
        # Step 1: fast candidate filtering by content-token F1 over bounded windows.
        win_sizes = sorted(
            {
                min(max_win, claim_len),
                min(max_win, max(min_win, claim_len - 2)),
                max_win,
            }
        )
        candidates: list[tuple[float, int, int]] = []
        for win_len in win_sizes:
            if win_len <= 0 or win_len > scan_limit:
                continue
            for i in range(scan_limit - win_len + 1):
                window_words = src_words[i : i + win_len]
                # Quick skip when the window does not share any claim content token.
                overlap_count = 0
                seen_hits: set[str] = set()
                for w in window_words:
                    if w in claim_content_set and w not in seen_hits:
                        seen_hits.add(w)
                        overlap_count += 1
                if overlap_count == 0:
                    continue
                unique_content = len({w for w in window_words if w not in _STOPWORDS})
                precision = overlap_count / max(1, unique_content)
                recall = overlap_count / len(claim_content_set)
                denom = precision + recall
                f1 = (2.0 * precision * recall) / denom if denom > 0 else 0.0
                if f1 > 0.25:
                    candidates.append((f1, i, i + win_len))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for f1_score, start_idx, end_idx in candidates[:12]:
            # Trim leading/trailing non-matching tokens for tighter highlight spans.
            lo = start_idx
            hi = end_idx - 1
            claim_set = set(claim_tokens)
            while lo < hi and src_words[lo] not in claim_set:
                lo += 1
            while hi > lo and src_words[hi] not in claim_set:
                hi -= 1
            trimmed_words = src_words[lo : hi + 1]
            seq_ratio = difflib.SequenceMatcher(None, claim_tokens, trimmed_words).ratio()
            combined = max(f1_score, 0.5 * f1_score + 0.5 * seq_ratio)
            if combined > best_score:
                best_score = combined
                best_span = (src_tokens[lo][1], src_tokens[hi][2])

    rounded_score = round(float(best_score), 3)
    if rounded_score >= min_score and best_span[0] >= 0 and best_span[1] > best_span[0]:
        start, end = best_span
        return (start, end, source_text[start:end], "fuzzy", rounded_score)
    return (-1, -1, "", "ungrounded", rounded_score)


def ground_answer(
    answer: str,
    sources: Sequence[object],
    min_score: float = 0.55,
) -> list[GroundedSpan]:
    """Map every cited claim in answer to its best matching span in retrieved sources."""
    by_exact_key: dict[tuple[str, int], list[tuple[int, str, int, str]]] = {}
    by_stem_key: dict[tuple[str, int], list[tuple[int, str, int, str]]] = {}
    for src_idx, raw_source in enumerate(sources):
        normalized = _normalize_source_entry(raw_source)
        if normalized is None:
            continue
        source_name, page, text = normalized
        entry = (src_idx, source_name, page, text)
        by_exact_key.setdefault((source_name.lower(), page), []).append(entry)
        stem = _PDF_SUFFIX_PATTERN.sub("", source_name).strip()
        if stem and stem.lower() != source_name.lower():
            by_stem_key.setdefault((stem.lower(), page), []).append(entry)

    spans: list[GroundedSpan] = []
    seen_pairs: set[tuple[str, str, int]] = set()
    status_rank: dict[SpanStatus, int] = {"exact": 2, "fuzzy": 1, "ungrounded": 0}

    for segment in _split_claim_segments(answer):
        citations = extract_citations(segment)
        if not citations:
            continue
        cleaned_claim = _clean_claim(segment)
        if not cleaned_claim:
            continue

        for citation in citations:
            parsed = _parse_normalized_citation(citation)
            if parsed is None:
                continue
            cit_source, cit_page = parsed
            cit_key = (cit_source.lower(), cit_page)
            matching_chunks = by_exact_key.get(cit_key) or by_stem_key.get(cit_key) or []
            canonical_source = matching_chunks[0][1] if matching_chunks else cit_source
            pair_key = (cleaned_claim.lower(), canonical_source.lower(), cit_page)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            if not matching_chunks:
                spans.append(
                    GroundedSpan(
                        claim=cleaned_claim,
                        source=cit_source,
                        page=cit_page,
                        start=-1,
                        end=-1,
                        matched_text="",
                        status="ungrounded",
                        score=0.0,
                        source_index=-1,
                    )
                )
                continue

            best: GroundedSpan | None = None
            for src_idx, src_name, page, text in matching_chunks:
                start, end, matched_text, status, score = align_claim_to_text(
                    cleaned_claim,
                    text,
                    min_score=min_score,
                )
                candidate = GroundedSpan(
                    claim=cleaned_claim,
                    source=src_name,
                    page=page,
                    start=start,
                    end=end,
                    matched_text=matched_text,
                    status=status,
                    score=score,
                    source_index=src_idx if status != "ungrounded" else -1,
                )
                if best is None or (
                    status_rank[candidate.status],
                    candidate.score,
                ) > (
                    status_rank[best.status],
                    best.score,
                ):
                    best = candidate
            if best is not None:
                spans.append(best)

    return spans


def _select_non_overlapping_highlights(
    raw_text: str,
    highlights: Sequence[tuple[int, int, str, SpanStatus, str]],
) -> tuple[list[tuple[int, int, str, SpanStatus, str]], dict[str, str]]:
    """Select non-overlapping highlight spans and map overlapping IDs to rendered marks."""
    valid = [
        (start, end, span_id, status, claim)
        for start, end, span_id, status, claim in highlights
        if 0 <= start < end <= len(raw_text) and status in {"exact", "fuzzy"}
    ]
    valid.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    non_overlapping: list[tuple[int, int, str, SpanStatus, str]] = []
    jump_map: dict[str, str] = {}
    cursor = 0
    for item in valid:
        start, end, span_id = item[0], item[1], item[2]
        if start < cursor:
            jump_map[span_id] = non_overlapping[-1][2]
            continue
        non_overlapping.append(item)
        jump_map[span_id] = span_id
        cursor = end
    return non_overlapping, jump_map


def _render_highlighted_text(
    raw_text: str,
    highlights: Sequence[tuple[int, int, str, SpanStatus, str]],
) -> str:
    """Escape raw_text and wrap non-overlapping highlight intervals in <mark> tags."""
    non_overlapping, _ = _select_non_overlapping_highlights(raw_text, highlights)
    return _format_selected_highlights(raw_text, non_overlapping)


def _format_selected_highlights(
    raw_text: str,
    non_overlapping: Sequence[tuple[int, int, str, SpanStatus, str]],
) -> str:
    """Escape raw_text and wrap pre-selected non-overlapping spans in <mark> tags."""
    parts: list[str] = []
    pos = 0
    for start, end, span_id, status, claim in non_overlapping:
        if start > pos:
            parts.append(html.escape(raw_text[pos:start], quote=True))
        css_cls = "hl-exact" if status == "exact" else "hl-fuzzy"
        safe_id = html.escape(span_id, quote=True)
        safe_title = html.escape(f"{status.upper()}: {claim[:140]}", quote=True)
        safe_slice = html.escape(raw_text[start:end], quote=True)
        parts.append(
            f'<mark class="{css_cls}" id="{safe_id}" data-span-id="{safe_id}" '
            f'title="{safe_title}">{safe_slice}</mark>'
        )
        pos = end
    if pos < len(raw_text):
        parts.append(html.escape(raw_text[pos:], quote=True))
    return "".join(parts)


_REPORT_CSS = """
:root {
  color-scheme: dark;
  --bg: #0d1117;
  --surface: #161b22;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --exact-bg: rgba(46, 160, 67, 0.28);
  --exact-bd: #3fb950;
  --fuzzy-bg: rgba(210, 153, 34, 0.28);
  --fuzzy-bd: #d29922;
  --bad-bg: rgba(248, 81, 73, 0.20);
  --bad-bd: #f85149;
  --accent: #58a6ff;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px 16px 64px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.55;
}
.container { max-width: 960px; margin: 0 auto; }
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 24px;
}
h1 { font-size: 1.4rem; margin: 0; }
.meta { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
.nav-controls { display: flex; gap: 8px; align-items: center; }
button {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 12px;
  cursor: pointer;
  font-size: 0.85rem;
}
button:hover:not(:disabled) { border-color: var(--accent); }
button:disabled { opacity: 0.45; cursor: not-allowed; }
.turn {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px;
  margin-bottom: 20px;
}
.question { font-weight: 600; margin: 0 0 10px; font-size: 1.05rem; }
.answer { white-space: pre-wrap; margin: 0 0 14px; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.badge {
  font-size: 0.78rem;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--border);
}
.badge-exact { background: var(--exact-bg); border-color: var(--exact-bd); }
.badge-fuzzy { background: var(--fuzzy-bg); border-color: var(--fuzzy-bd); }
.badge-ungrounded { background: var(--bad-bg); border-color: var(--bad-bd); }
.claims { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.claim-pill {
  text-align: left;
  font-size: 0.8rem;
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text);
  cursor: pointer;
}
.claim-pill.exact { border-left: 3px solid var(--exact-bd); }
.claim-pill.fuzzy { border-left: 3px solid var(--fuzzy-bd); }
.claim-pill.ungrounded { border-left: 3px solid var(--bad-bd); opacity: 0.85; cursor: default; }
.source-card {
  border-top: 1px solid var(--border);
  padding-top: 12px;
  margin-top: 12px;
}
.source-title { font-size: 0.88rem; color: var(--accent); margin-bottom: 6px; font-weight: 600; }
.source-text {
  white-space: pre-wrap;
  font-size: 0.88rem;
  color: var(--muted);
  background: var(--bg);
  padding: 10px 12px;
  border-radius: 6px;
  border: 1px solid var(--border);
}
mark.hl-exact {
  background: var(--exact-bg);
  border-bottom: 2px solid var(--exact-bd);
  color: var(--text);
  border-radius: 3px;
  padding: 0 2px;
}
mark.hl-fuzzy {
  background: var(--fuzzy-bg);
  border-bottom: 2px solid var(--fuzzy-bd);
  color: var(--text);
  border-radius: 3px;
  padding: 0 2px;
}
mark.active-pulse {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.empty { color: var(--muted); text-align: center; padding: 36px 12px; }
"""

_REPORT_JS = """
(function () {
  const marks = Array.from(document.querySelectorAll('mark[data-span-id]'));
  const prevBtn = document.getElementById('prev-hl');
  const nextBtn = document.getElementById('next-hl');
  const counter = document.getElementById('hl-counter');
  let idx = -1;

  function updateCounter() {
    if (!marks.length) {
      counter.textContent = '0 highlights';
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      return;
    }
    counter.textContent = (idx >= 0 ? (idx + 1) : 0) + ' / ' + marks.length;
    prevBtn.disabled = false;
    nextBtn.disabled = false;
  }

  function focusMark(targetIdx) {
    if (!marks.length) return;
    marks.forEach(m => m.classList.remove('active-pulse'));
    idx = (targetIdx + marks.length) % marks.length;
    const el = marks[idx];
    el.classList.add('active-pulse');
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    updateCounter();
  }

  prevBtn.addEventListener('click', () => focusMark(idx - 1));
  nextBtn.addEventListener('click', () => focusMark(idx + 1));

  document.querySelectorAll('[data-jump-id]').forEach(btn => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-jump-id');
      const found = marks.findIndex(m => m.getAttribute('data-span-id') === targetId);
      if (found >= 0) focusMark(found);
    });
  });

  updateCounter();
})();
"""


def build_html_evidence_report(
    session: dict,
    active_sources: list[str] | None = None,
) -> str:
    """Build a self-contained offline HTML5 report with highlighted citation spans."""
    title = str(session.get("title") or "local-pdf-rag Evidence Report").strip()
    safe_title = html.escape(title, quote=True)
    sources_meta = active_sources if active_sources is not None else list(
        session.get("active_sources") or []
    )
    turns = list(session.get("turns") or [])

    if sources_meta:
        meta_line = "PDFs: " + ", ".join(html.escape(str(s), quote=True) for s in sources_meta)
    else:
        meta_line = f"{len(turns)} turn(s)"

    turn_blocks: list[str] = []
    span_seq = 0

    for turn_idx, turn in enumerate(turns, start=1):
        question = str(turn.get("question") or "")
        answer = str(turn.get("answer") or "")
        raw_sources = list(turn.get("sources") or [])
        grounded = ground_answer(answer, raw_sources)

        exact_count = sum(1 for sp in grounded if sp.status == "exact")
        fuzzy_count = sum(1 for sp in grounded if sp.status == "fuzzy")
        ungrounded_count = sum(1 for sp in grounded if sp.status == "ungrounded")

        # Assign highlight IDs strictly to each matched source card index.
        source_highlights: dict[int, list[tuple[int, int, str, SpanStatus, str]]] = {}
        span_ids: list[str | None] = []

        for sp in grounded:
            if (
                sp.status in {"exact", "fuzzy"}
                and sp.source_index >= 0
                and sp.start >= 0
                and sp.end > sp.start
            ):
                span_seq += 1
                span_id = f"span-{span_seq}"
                source_highlights.setdefault(sp.source_index, []).append(
                    (sp.start, sp.end, span_id, sp.status, sp.claim)
                )
                span_ids.append(span_id)
            else:
                span_ids.append(None)

        source_cards: list[str] = []
        jump_targets: dict[str, str] = {}
        for src_idx, src_item in enumerate(raw_sources):
            normalized = _normalize_source_entry(src_item)
            if normalized is None:
                continue
            src_name, page, text = normalized
            safe_src = html.escape(src_name, quote=True)
            selected, card_jump_map = _select_non_overlapping_highlights(
                text,
                source_highlights.get(src_idx, []),
            )
            jump_targets.update(card_jump_map)
            rendered_text = _format_selected_highlights(text, selected)
            source_cards.append(
                f'<div class="source-card">'
                f'<div class="source-title">{safe_src}, p. {page}</div>'
                f'<div class="source-text">{rendered_text}</div>'
                f'</div>'
            )

        claim_pills: list[str] = []
        for sp, span_id in zip(grounded, span_ids, strict=False):
            short_claim = sp.claim if len(sp.claim) <= 90 else sp.claim[:87] + "..."
            safe_claim = html.escape(short_claim, quote=True)
            safe_ref = html.escape(f"[{sp.source}, p. {sp.page}]", quote=True)
            target_id = jump_targets.get(span_id) if span_id is not None else None
            if target_id is not None:
                claim_pills.append(
                    f'<button type="button" class="claim-pill {sp.status}" '
                    f'data-jump-id="{target_id}">'
                    f'<strong>{sp.status.upper()} ({sp.score:.2f})</strong> '
                    f'{safe_claim} <span class="meta">{safe_ref}</span></button>'
                )
            else:
                claim_pills.append(
                    f'<span class="claim-pill ungrounded">'
                    f'<strong>UNGROUNDED</strong> {safe_claim} '
                    f'<span class="meta">{safe_ref}</span></span>'
                )

        badges_html = (
            f'<div class="badges">'
            f'<span class="badge badge-exact">Exact: {exact_count}</span>'
            f'<span class="badge badge-fuzzy">Fuzzy: {fuzzy_count}</span>'
            f'<span class="badge badge-ungrounded">Ungrounded: {ungrounded_count}</span>'
            f'</div>'
        )
        claims_html = f'<div class="claims">{"".join(claim_pills)}</div>' if claim_pills else ""
        sources_html = "".join(source_cards)

        turn_blocks.append(
            f'<section class="turn" id="turn-{turn_idx}">'
            f'<div class="question">{turn_idx}. {html.escape(question, quote=True)}</div>'
            f'{badges_html}'
            f'<div class="answer">{html.escape(answer, quote=True)}</div>'
            f'{claims_html}'
            f'{sources_html}'
            f'</section>'
        )

    body_content = (
        "".join(turn_blocks)
        if turn_blocks
        else '<div class="empty">No chat turns recorded in this report.</div>'
    )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{safe_title}</title>\n"
        f"  <style>{_REPORT_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="container">\n'
        "    <header>\n"
        "      <div>\n"
        f"        <h1>{safe_title}</h1>\n"
        f'        <div class="meta">{meta_line}</div>\n'
        "      </div>\n"
        '      <div class="nav-controls">\n'
        '        <span id="hl-counter" class="meta">0 highlights</span>\n'
        '        <button type="button" id="prev-hl">Prev</button>\n'
        '        <button type="button" id="next-hl">Next</button>\n'
        "      </div>\n"
        "    </header>\n"
        f"    {body_content}\n"
        "  </div>\n"
        f"  <script>{_REPORT_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )
