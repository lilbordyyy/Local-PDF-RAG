"""CPU embedding wrapper and persistent FAISS vector store."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from local_pdf_rag.ingest import Chunk, ingest_pdf


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float32 array of shape (len(texts), dim)."""
        ...


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Convert to contiguous float32 and L2-normalize each row safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _make_safe_id(source: str) -> str:
    """Build a filesystem-safe, collision-resistant ID for a PDF filename."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source).strip("._-") or "document"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    return f"{stem}_{digest}"


class SentenceTransformerEmbedder:
    """Lazy SentenceTransformer embedder pinned to CPU by default."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        raw = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _normalize_vectors(raw)


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with its cosine similarity score."""

    chunk: Chunk
    score: float


class VectorStore:
    """Persistent FAISS store with per-PDF library files and source filtering."""

    def __init__(self, data_dir: Path | str = "data", embedder: Embedder | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.library_dir = self.data_dir / "library"
        self.index_dir = self.data_dir / "index"
        self.manifest_path = self.library_dir / "manifest.json"
        self.faiss_index_path = self.index_dir / "faiss.index"
        self.chunks_path = self.index_dir / "chunks.json"
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder()

        self._manifest: dict[str, str] = {}
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []
        self._revision: int = 0

        self._load()

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Read-only view of all indexed chunks."""
        return tuple(self._chunks)

    @property
    def revision(self) -> int:
        """Monotonic counter bumped whenever the index changes."""
        return self._revision

    def _load(self) -> None:
        """Load persisted manifest, chunks metadata, and FAISS index if present."""
        if self.manifest_path.exists():
            raw_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_manifest, dict):
                self._manifest = {str(k): str(v) for k, v in raw_manifest.items()}

        if self.chunks_path.exists():
            raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self._chunks = [Chunk(**item) for item in raw_chunks]

        if self.faiss_index_path.exists():
            self._index = faiss.read_index(str(self.faiss_index_path))
        else:
            self._index = None

    def _ensure_dirs(self) -> None:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _save_manifest(self) -> None:
        self._ensure_dirs()
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _remove_library_files(self, safe_id: str) -> None:
        for suffix in (".json", ".npy"):
            path = self.library_dir / f"{safe_id}{suffix}"
            if path.exists():
                path.unlink()

    def _rebuild_index(self) -> None:
        """Rebuild the unified FAISS index and chunk list from library files."""
        self._ensure_dirs()
        all_chunks: list[Chunk] = []
        embedding_blocks: list[np.ndarray] = []

        for source in sorted(self._manifest):
            safe_id = self._manifest[source]
            meta_path = self.library_dir / f"{safe_id}.json"
            vec_path = self.library_dir / f"{safe_id}.npy"
            if not meta_path.exists() or not vec_path.exists():
                continue

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            doc_chunks = [Chunk(**item) for item in meta["chunks"]]
            doc_vectors = _normalize_vectors(np.load(vec_path))
            if len(doc_chunks) != doc_vectors.shape[0]:
                raise ValueError(f"Chunk/vector count mismatch for {source}")

            all_chunks.extend(doc_chunks)
            embedding_blocks.append(doc_vectors)

        if not embedding_blocks:
            self._index = None
            self._chunks = []
            self._revision += 1
            if self.faiss_index_path.exists():
                self.faiss_index_path.unlink()
            self.chunks_path.write_text("[]", encoding="utf-8")
            return

        matrix = np.ascontiguousarray(np.vstack(embedding_blocks), dtype=np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        self._index = index
        self._chunks = all_chunks
        self._revision += 1

        faiss.write_index(index, str(self.faiss_index_path))
        self.chunks_path.write_text(
            json.dumps([asdict(chunk) for chunk in all_chunks], indent=2),
            encoding="utf-8",
        )

    def add_pdf(self, pdf_path: Path | str, chunk_size: int = 450, overlap: int = 60) -> int:
        """Ingest a PDF file and add its chunks to the persistent store."""
        path = Path(pdf_path)
        chunks = ingest_pdf(path, chunk_size=chunk_size, overlap=overlap)
        return self.add_chunks(path.name, chunks)

    def add_chunks(self, source: str, chunks: list[Chunk]) -> int:
        """Add or replace all chunks for a single PDF source."""
        self._ensure_dirs()

        existing_id = self._manifest.pop(source, None)
        if existing_id is not None:
            self._remove_library_files(existing_id)

        if not chunks:
            self._save_manifest()
            self._rebuild_index()
            return 0

        texts = [chunk.text for chunk in chunks]
        vectors = _normalize_vectors(self.embedder.embed(texts))
        if vectors.shape[0] != len(chunks):
            raise ValueError("Embedder returned a different number of vectors than chunks")

        safe_id = _make_safe_id(source)
        pages = sorted({chunk.page for chunk in chunks})
        meta = {
            "source": source,
            "pages": pages,
            "chunks": [asdict(chunk) for chunk in chunks],
        }

        (self.library_dir / f"{safe_id}.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        np.save(self.library_dir / f"{safe_id}.npy", vectors)

        self._manifest[source] = safe_id
        self._save_manifest()
        self._rebuild_index()
        return len(chunks)

    def delete_pdf(self, source: str) -> bool:
        """Remove a PDF and its vectors from the library and rebuild the index."""
        safe_id = self._manifest.pop(source, None)
        if safe_id is None:
            return False

        self._remove_library_files(safe_id)
        self._save_manifest()
        self._rebuild_index()
        return True

    def list_pdfs(self) -> list[dict[str, str | int]]:
        """Return sorted summary entries for all indexed PDFs."""
        items: list[dict[str, str | int]] = []
        for source in sorted(self._manifest):
            safe_id = self._manifest[source]
            meta_path = self.library_dir / f"{safe_id}.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            items.append(
                {
                    "source": source,
                    "chunks": len(meta.get("chunks", [])),
                    "pages": len(meta.get("pages", [])),
                }
            )
        return items

    def search(
        self,
        query: str,
        top_k: int = 5,
        sources: list[str] | None = None,
    ) -> list[SearchResult]:
        """Return top-k matching chunks ordered by cosine similarity."""
        if (
            self._index is None
            or self._index.ntotal == 0
            or top_k <= 0
            or not query.strip()
        ):
            return []

        allowed_sources = set(sources) if sources else None
        query_vec = _normalize_vectors(self.embedder.embed([query]))
        k = self._index.ntotal if allowed_sources is not None else min(top_k, self._index.ntotal)

        scores, indices = self._index.search(query_vec, k)
        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            chunk = self._chunks[int(idx)]
            if allowed_sources is not None and chunk.source not in allowed_sources:
                continue
            results.append(SearchResult(chunk=chunk, score=float(score)))
            if len(results) >= top_k:
                break
        return results
