"""Hybrid BM25 + FAISS retrieval using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Literal, Protocol

from rank_bm25 import BM25Okapi

from local_pdf_rag.config import get_model_cache_dir
from local_pdf_rag.ingest import Chunk
from local_pdf_rag.store import SearchResult, VectorStore, _is_cache_miss_error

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


class Reranker(Protocol):
    """Protocol for query-document cross-encoder rerankers."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return a relevance score for each (query, text) pair."""
        ...


class CrossEncoderReranker:
    """Lazy CPU cross-encoder reranker backed by FastEmbed and ONNX Runtime."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: Path | str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = get_model_cache_dir(cache_dir)
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    kwargs: dict[str, object] = {
                        "model_name": self.model_name,
                        "cache_dir": str(self.cache_dir),
                        "providers": ["CPUExecutionProvider"],
                    }
                    if self.threads is not None:
                        kwargs["threads"] = self.threads
                    try:
                        self._model = TextCrossEncoder(local_files_only=True, **kwargs)
                    except (OSError, ValueError) as exc:
                        if not _is_cache_miss_error(exc):
                            raise
                        self._model = TextCrossEncoder(local_files_only=False, **kwargs)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = self._get_model()
        raw = model.rerank(query, texts, batch_size=32)
        return [float(score) for score in raw]


class HybridRetriever:
    """Combines FAISS semantic search with Lucene BM25 keyword search via RRF."""

    def __init__(
        self,
        store: VectorStore,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0")
        self.store = store
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.last_rerank_error: str | None = None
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
        corpus = [
            tokenize(f"{Path(chunk.source).stem} {chunk.text}", remove_stopwords=True)
            for chunk in chunks
        ]
        if sum(len(doc) for doc in corpus) == 0:
            self._bm25 = None
            return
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
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        """Retrieve top-k chunks using semantic or hybrid RRF, with optional reranking."""
        if top_k <= 0 or not query.strip():
            return []
        candidate_k = max(top_k * 4, 20)
        will_rerank = self.reranker is not None and use_reranker
        rerank_k = min(max(top_k * 2, 10), 14)
        if mode == "semantic":
            candidates = self.store.search(
                query,
                top_k=rerank_k if will_rerank else top_k,
                sources=sources,
            )
            return self._apply_reranker(query, candidates, top_k=top_k, enabled=will_rerank)
        if mode != "hybrid":
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        if sources is not None:
            allowed_sources = set(sources)
            if not allowed_sources:
                return []
        else:
            allowed_sources = None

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
        pool_limit = rerank_k if will_rerank else top_k
        candidates = [
            SearchResult(chunk=chunk_by_id[cid], score=rrf_scores[cid])
            for cid in ranked_ids[:pool_limit]
        ]
        return self._apply_reranker(query, candidates, top_k=top_k, enabled=will_rerank)

    def _apply_reranker(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
        enabled: bool,
    ) -> list[SearchResult]:
        self.last_rerank_error = None
        if not enabled or self.reranker is None or len(candidates) <= 1:
            return candidates[:top_k]
        try:
            rerank_texts = [
                f"{Path(item.chunk.source).stem}: {item.chunk.text}" for item in candidates
            ]
            scores = self.reranker.score(query, rerank_texts)
            if len(scores) != len(candidates):
                raise ValueError("Reranker returned a different number of scores than candidates")
        except Exception as exc:
            self.last_rerank_error = str(exc)
            return candidates[:top_k]
        scored = [
            (float(r_score), item.score, item.chunk.chunk_id, item.chunk)
            for item, r_score in zip(candidates, scores, strict=False)
        ]
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        return [
            SearchResult(chunk=row[3], score=row[0])
            for row in scored[:top_k]
        ]
