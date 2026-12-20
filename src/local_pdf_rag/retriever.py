"""Hybrid BM25 + FAISS retrieval using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from typing import Literal

from rank_bm25 import BM25Okapi

from local_pdf_rag.ingest import Chunk
from local_pdf_rag.store import SearchResult, VectorStore

RetrievalMode = Literal["semantic", "hybrid"]

# Matches Unicode word tokens (including Greek/accents) and compound formulas (W_net, v^2, n-1).
TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:[._^/-][^\W_]+)*|[ΔσΩαβγθλμπρτφωΣΠ∫√±≈≠≤≥]"
)

# Common English stopwords stripped from standalone BM25 tokens so filler words
# do not distort rankings. Sub-parts extracted from compound formulas keep symbols like "a".
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that",
        "the", "this", "to", "vs", "was", "what", "when", "where", "which",
        "who", "why", "will", "with",
    }
)


class _LuceneBM25(BM25Okapi):
    """BM25Okapi with Lucene IDF: strictly positive on 1-chunk corpora, 0.0 on zero matches."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text while preserving formulas, Unicode/Greek symbols, and syllabus terms."""
    lowered = text.lower()
    raw_tokens = TOKEN_PATTERN.findall(lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        is_compound = any(sep in tok for sep in ("_", "-", "^", "/", "."))
        if remove_stopwords and not is_compound and tok in STOPWORDS:
            continue
        tokens.append(tok)
        if is_compound:
            parts = [p for p in re.split(r"[._^/-]+", tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class HybridRetriever:
    """Combines FAISS semantic search with Lucene BM25 keyword search via RRF."""

    def __init__(self, store: VectorStore, rrf_k: int = 60) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0")
        self.store = store
        self.rrf_k = rrf_k
        self._cached_revision: int = -1
        self._bm25: _LuceneBM25 | None = None
        self._bm25_chunks: tuple[Chunk, ...] = ()

    def _ensure_bm25(self) -> None:
        """Rebuild the in-memory BM25 index only when the store changes."""
        self.store.reload()
        if self._cached_revision == self.store.revision:
            return
        chunks = self.store.chunks
        self._bm25_chunks = chunks
        self._cached_revision = self.store.revision
        if not chunks:
            self._bm25 = None
            return
        corpus = [tokenize(chunk.text, remove_stopwords=True) for chunk in chunks]
        self._bm25 = _LuceneBM25(corpus)

    def _bm25_rank(
        self,
        query: str,
        allowed_sources: set[str] | None,
        limit: int,
    ) -> list[Chunk]:
        self._ensure_bm25()
        if self._bm25 is None or not self._bm25_chunks:
            return []
        query_tokens = tokenize(query, remove_stopwords=True) or tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[float, int, Chunk]] = []
        for idx, (chunk, score) in enumerate(zip(self._bm25_chunks, scores, strict=False)):
            if score <= 0.0:
                continue
            if allowed_sources is not None and chunk.source not in allowed_sources:
                continue
            scored.append((float(score), -idx, chunk))
        scored.sort(reverse=True)
        return [item[2] for item in scored[:limit]]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        sources: list[str] | None = None,
    ) -> list[SearchResult]:
        """Retrieve top-k chunks using either semantic-only or hybrid RRF."""
        if top_k <= 0 or not query.strip():
            return []
        if mode == "semantic":
            return self.store.search(query, top_k=top_k, sources=sources)
        if mode != "hybrid":
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        if sources is not None:
            allowed_sources = set(sources)
            if not allowed_sources:
                return []
        else:
            allowed_sources = None

        candidate_k = max(top_k * 4, 20)
        semantic_results = self.store.search(query, top_k=candidate_k, sources=sources)
        bm25_chunks = self._bm25_rank(query, allowed_sources=allowed_sources, limit=candidate_k)

        if not semantic_results and not bm25_chunks:
            return []

        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        for rank, item in enumerate(semantic_results, start=1):
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.2 / (self.rrf_k + rank)

        for rank, chunk in enumerate(bm25_chunks, start=1):
            cid = chunk.chunk_id
            chunk_by_id[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.8 / (self.rrf_k + rank)

        ranked_ids = sorted(
            rrf_scores,
            key=lambda cid: (-rrf_scores[cid], cid),
        )
        return [
            SearchResult(chunk=chunk_by_id[cid], score=rrf_scores[cid])
            for cid in ranked_ids[:top_k]
        ]
