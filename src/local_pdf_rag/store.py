"""FastEmbed wrapper and persistent FAISS vector store."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from local_pdf_rag.config import get_model_cache_dir
from local_pdf_rag.ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    ProgressCallback,
    ingest_pdf,
)

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when an existing store was built with a different embedding model."""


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
    """Build a unique, filesystem-safe, length-capped ID for a PDF generation."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source).strip("._-") or "document"
    stem = stem[:70].rstrip("._-") or "document"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]
    nonce = uuid.uuid4().hex[:8]
    return f"{stem}_{digest}_{nonce}"


def _replace_with_retry(src: Path, dst: Path, attempts: int = 5, delay: float = 0.05) -> None:
    """Replace dst with src, retrying briefly on transient Windows PermissionError."""
    for idx in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if idx + 1 >= attempts:
                raise
            time.sleep(delay)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to path using a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        _replace_with_retry(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Stream-copy src to dst atomically without buffering the entire file in RAM."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with open(src, "rb") as src_handle, os.fdopen(fd, "wb") as dst_handle:
            shutil.copyfileobj(src_handle, dst_handle)
        _replace_with_retry(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _chunk_sort_key(chunk: Chunk) -> tuple[int, int]:
    """Sort chunks by numeric (page, chunk_index) so ::c2 precedes ::c10."""
    suffix = chunk.chunk_id.rsplit("::c", 1)[-1]
    try:
        idx = int(suffix)
    except ValueError:
        idx = 0
    return (chunk.page, idx)


def _embed_text(chunk: Chunk) -> str:
    """Include PDF filename stem in embedding text without mutating displayed chunk.text."""
    return f"{Path(chunk.source).stem}: {chunk.text}"


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, array)
    _atomic_write_bytes(path, buf.getvalue())


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def _is_cache_miss_error(exc: Exception) -> bool:
    """Return True when an offline model load error indicates a local cache miss."""
    if isinstance(exc, OSError):
        return True
    if isinstance(exc, ValueError):
        msg = str(exc).lower()
        return "not supported" not in msg and "not available" not in msg
    return False


class FastEmbedEmbedder:
    """Lazy CPU ONNX embedding model backed by FastEmbed."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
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
                    from fastembed import TextEmbedding

                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    kwargs: dict[str, object] = {
                        "model_name": self.model_name,
                        "cache_dir": str(self.cache_dir),
                        "providers": ["CPUExecutionProvider"],
                    }
                    if self.threads is not None:
                        kwargs["threads"] = self.threads
                    try:
                        self._model = TextEmbedding(local_files_only=True, **kwargs)
                    except (OSError, ValueError) as exc:
                        if not _is_cache_miss_error(exc):
                            raise
                        self._model = TextEmbedding(local_files_only=False, **kwargs)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        raw = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
        return _normalize_vectors(raw)


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with its cosine similarity score."""

    chunk: Chunk
    score: float


class VectorStore:
    """Persistent FAISS store with lockfile, atomic writes, and safe page-range merging."""

    def __init__(self, data_dir: Path | str = "data", embedder: Embedder | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.library_dir = self.data_dir / "library"
        self.files_dir = self.data_dir / "files"
        self.index_dir = self.data_dir / "index"
        self.manifest_path = self.library_dir / "manifest.json"
        self.faiss_index_path = self.index_dir / "faiss.index"
        self.chunks_path = self.index_dir / "chunks.json"
        self.meta_path = self.index_dir / "meta.json"
        self.lock_path = self.data_dir / ".store.lock"
        self.embedder: Embedder = embedder or FastEmbedEmbedder()

        self._manifest: dict[str, str] = {}
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []
        self._pdf_summaries: list[dict[str, str | int]] = []
        self._source_indices: dict[str, list[int]] = {}
        self._revision: int = 0
        self._state_sig: tuple[tuple[int, int] | None, ...] = (None, None, None, None)
        self._thread_lock = threading.RLock()
        self._lock_depth: int = 0
        self._batch_depth: int = 0
        self._batch_pending: dict[str, str] = {}
        self._batch_old_ids: list[str] = []
        self._batch_staged_ids: list[str] = []

        self._load()

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Read-only view of all indexed chunks."""
        return tuple(self._chunks)

    @property
    def revision(self) -> int:
        """Monotonic counter bumped whenever the index changes."""
        return self._revision

    @contextmanager
    def _write_lock(self):
        """Cross-platform advisory lock protecting concurrent store mutations."""
        with self._thread_lock:
            self._lock_depth += 1
            lock_file = None
            locked = False
            try:
                if self._lock_depth == 1:
                    self.data_dir.mkdir(parents=True, exist_ok=True)
                    lock_file = open(self.lock_path, "a+b")
                    if os.name == "nt":
                        import msvcrt

                        lock_file.seek(0)
                        deadline = time.monotonic() + 60.0
                        while True:
                            try:
                                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                                locked = True
                                break
                            except OSError:
                                if time.monotonic() >= deadline:
                                    raise
                                time.sleep(0.1)
                    else:
                        import fcntl

                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                        locked = True
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0 and lock_file is not None:
                    try:
                        if locked:
                            if os.name == "nt":
                                import msvcrt

                                lock_file.seek(0)
                                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                            else:
                                import fcntl

                                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    finally:
                        lock_file.close()

    def _safe_library_path(self, safe_id: str, suffix: str) -> Path | None:
        """Validate safe_id and ensure resolved path stays inside library_dir."""
        if not SAFE_ID_PATTERN.match(safe_id) or ".." in safe_id:
            return None
        lib_resolved = self.library_dir.resolve()
        candidate = (self.library_dir / f"{safe_id}{suffix}").resolve()
        if candidate.parent != lib_resolved:
            return None
        return candidate

    def _safe_files_path(self, safe_id: str, suffix: str = ".pdf") -> Path | None:
        """Validate safe_id and ensure resolved path stays inside files_dir."""
        if not SAFE_ID_PATTERN.match(safe_id) or ".." in safe_id:
            return None
        files_resolved = self.files_dir.resolve()
        candidate = (self.files_dir / f"{safe_id}{suffix}").resolve()
        if candidate.parent != files_resolved:
            return None
        return candidate

    def get_pdf_path(self, source: str) -> Path | None:
        """Return the stored local PDF copy for source, if available."""
        self.reload()
        safe_id = self._manifest.get(source)
        if not safe_id:
            return None
        pdf_path = self._safe_files_path(safe_id, ".pdf")
        if pdf_path is None or not pdf_path.exists():
            return None
        return pdf_path

    def _current_state_sig(self) -> tuple[tuple[int, int] | None, ...]:
        return (
            _file_sig(self.manifest_path),
            _file_sig(self.chunks_path),
            _file_sig(self.faiss_index_path),
            _file_sig(self.meta_path),
        )

    def _read_manifest_dict(self) -> dict[str, str]:
        if not self.manifest_path.exists():
            return {}
        try:
            raw_text = self.manifest_path.read_text(encoding="utf-8")
            raw_manifest = json.loads(raw_text)
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(
                f"Library manifest could not be read ({self.manifest_path}): {exc}. "
                "Restore or delete manifest.json before adding PDFs to avoid data loss."
            ) from exc
        if not isinstance(raw_manifest, dict):
            raise RuntimeError(
                f"Library manifest is invalid ({self.manifest_path}): expected a JSON object."
            )
        return {
            str(k): str(v)
            for k, v in raw_manifest.items()
            if SAFE_ID_PATTERN.match(str(v)) and ".." not in str(v)
        }

    def _read_stored_embedding_model(self) -> str | None:
        if not self.meta_path.exists():
            return None
        try:
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if not isinstance(raw, dict):
            return None
        value = raw.get("embedding_model")
        return str(value) if value else None

    def _check_embedding_model(self) -> None:
        if not self._manifest:
            return
        expected_model = getattr(self.embedder, "model_name", None)
        if not expected_model:
            return
        stored_model = self._read_stored_embedding_model()
        if stored_model != expected_model:
            raise EmbeddingModelMismatchError(
                f"Existing library was indexed with '{stored_model or 'unknown (v1.x)'}', "
                f"but active embedder is '{expected_model}'. "
                "Re-index your PDFs (or remove data\\) before searching."
            )

    def reload(self, force: bool = False) -> bool:
        """Reload store state from disk if manifest/chunks/index changed externally."""
        sig = self._current_state_sig()
        if not force and sig == self._state_sig:
            return False
        self._load()
        return True

    def _load(self) -> None:
        """Load persisted manifest, chunks metadata, and FAISS index safely."""
        self._manifest = self._read_manifest_dict()
        self._chunks = []
        self._index = None
        needs_rebuild = False

        if self.chunks_path.exists():
            try:
                raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                self._chunks = [Chunk(**item) for item in raw_chunks]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                self._chunks = []
                needs_rebuild = True

        if self.faiss_index_path.exists():
            try:
                raw_bytes = self.faiss_index_path.read_bytes()
                if raw_bytes:
                    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                    self._index = faiss.deserialize_index(buf)
            except (ValueError, RuntimeError, OSError):
                self._index = None
                needs_rebuild = True

        if self._index is not None and len(self._chunks) != self._index.ntotal:
            needs_rebuild = True
        elif self._index is None and self._manifest:
            needs_rebuild = True

        self._check_embedding_model()

        if needs_rebuild:
            with self._write_lock():
                self._manifest = self._read_manifest_dict()
                self._rebuild_index(self._manifest)
        else:
            self._revision += 1

        self._state_sig = self._current_state_sig()
        self._refresh_pdf_summaries()

    def _refresh_pdf_summaries(self) -> None:
        """Compute sorted per-PDF chunk/page counts and index offsets in memory."""
        chunk_counts: dict[str, int] = {}
        page_sets: dict[str, set[int]] = {}
        source_indices: dict[str, list[int]] = {}
        for idx, chunk in enumerate(self._chunks):
            src = chunk.source
            if src not in self._manifest:
                continue
            chunk_counts[src] = chunk_counts.get(src, 0) + 1
            page_sets.setdefault(src, set()).add(chunk.page)
            source_indices.setdefault(src, []).append(idx)
        self._source_indices = source_indices
        self._pdf_summaries = [
            {
                "source": source,
                "chunks": chunk_counts[source],
                "pages": len(page_sets[source]),
            }
            for source in sorted(chunk_counts)
        ]

    @contextmanager
    def batch(self):
        """Defer FAISS index rebuild and manifest commit until the outer block exits."""
        self._batch_depth += 1
        try:
            yield
        except Exception:
            if self._batch_depth == 1:
                self._batch_pending.clear()
                self._batch_old_ids.clear()
                active_ids = set(self._manifest.values())
                for pending_id in self._batch_staged_ids:
                    if pending_id not in active_ids:
                        self._remove_library_files(pending_id)
                self._batch_staged_ids.clear()
            raise
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                pending = dict(self._batch_pending)
                old_ids = list(self._batch_old_ids)
                self._batch_pending.clear()
                self._batch_old_ids.clear()
                if pending:
                    try:
                        with self._write_lock():
                            disk_manifest = self._read_manifest_dict()
                            new_manifest = dict(disk_manifest)
                            new_manifest.update(pending)
                            appended = False
                            if (
                                not old_ids
                                and self._index is not None
                                and len(self._chunks) == self._index.ntotal
                                and disk_manifest == self._manifest
                                and not any(src in disk_manifest for src in pending)
                            ):
                                added_chunks: list[Chunk] = []
                                added_blocks: list[np.ndarray] = []
                                dims_ok = True
                                for source in sorted(pending):
                                    safe_id = pending[source]
                                    meta_path = self._safe_library_path(safe_id, ".json")
                                    vec_path = self._safe_library_path(safe_id, ".npy")
                                    if (
                                        meta_path is None
                                        or vec_path is None
                                        or not meta_path.exists()
                                        or not vec_path.exists()
                                    ):
                                        dims_ok = False
                                        break
                                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                                    doc_chunks = [Chunk(**item) for item in meta["chunks"]]
                                    doc_vectors = _normalize_vectors(np.load(vec_path))
                                    if (
                                        len(doc_chunks) != doc_vectors.shape[0]
                                        or doc_vectors.shape[1] != self._index.d
                                    ):
                                        dims_ok = False
                                        break
                                    added_chunks.extend(doc_chunks)
                                    added_blocks.append(doc_vectors)
                                if dims_ok and added_blocks:
                                    added_matrix = np.ascontiguousarray(
                                        np.vstack(added_blocks), dtype=np.float32
                                    )
                                    self._append_to_index(added_chunks, added_matrix)
                                    appended = True
                            if not appended:
                                self._rebuild_index(new_manifest)
                            self._commit_manifest(new_manifest)
                            active_ids = set(new_manifest.values())
                            for old_id in old_ids:
                                if old_id not in active_ids:
                                    self._remove_library_files(old_id)
                        self._batch_staged_ids.clear()
                    except Exception:
                        active_ids = set(self._manifest.values())
                        for pending_id in self._batch_staged_ids:
                            if pending_id not in active_ids:
                                self._remove_library_files(pending_id)
                        self._batch_staged_ids.clear()
                        raise

    def _ensure_dirs(self) -> None:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _remove_library_files(self, safe_id: str) -> None:
        for suffix in (".json", ".npy"):
            path = self._safe_library_path(safe_id, suffix)
            if path is not None and path.exists():
                path.unlink()
        pdf_path = self._safe_files_path(safe_id, ".pdf")
        if pdf_path is not None and pdf_path.exists():
            pdf_path.unlink()

    def _persist_index(self, index: faiss.IndexFlatIP, chunks: list[Chunk]) -> None:
        """Atomically persist the FAISS index, compact chunks JSON, and model metadata."""
        serialized = faiss.serialize_index(index).tobytes()
        _atomic_write_bytes(self.faiss_index_path, serialized)
        _atomic_write_text(
            self.chunks_path,
            json.dumps([asdict(chunk) for chunk in chunks], separators=(",", ":")),
        )
        embed_model = getattr(self.embedder, "model_name", None)
        if embed_model:
            _atomic_write_text(
                self.meta_path,
                json.dumps({"embedding_model": str(embed_model)}, indent=2),
            )

    def _append_to_index(self, new_chunks: list[Chunk], new_vectors: np.ndarray) -> None:
        """Incrementally append new chunks/vectors to the loaded FAISS index and persist."""
        if self._index is None:
            raise RuntimeError("Cannot append to an uninitialized FAISS index.")
        vectors = np.ascontiguousarray(new_vectors, dtype=np.float32)
        self._index.add(vectors)
        updated_chunks = [*self._chunks, *new_chunks]
        try:
            self._persist_index(self._index, updated_chunks)
        except Exception:
            self._load()
            raise
        self._chunks = updated_chunks
        self._revision += 1
        self._refresh_pdf_summaries()

    def _rebuild_index(self, manifest: dict[str, str]) -> None:
        """Rebuild and atomically persist the unified FAISS index and chunk list."""
        self._ensure_dirs()
        all_chunks: list[Chunk] = []
        embedding_blocks: list[np.ndarray] = []

        for source in sorted(manifest):
            safe_id = manifest[source]
            meta_path = self._safe_library_path(safe_id, ".json")
            vec_path = self._safe_library_path(safe_id, ".npy")
            if meta_path is None or vec_path is None:
                continue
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
            if self.meta_path.exists():
                self.meta_path.unlink()
            _atomic_write_text(self.chunks_path, "[]")
            self._refresh_pdf_summaries()
            return

        matrix = np.ascontiguousarray(np.vstack(embedding_blocks), dtype=np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        self._persist_index(index, all_chunks)

        self._index = index
        self._chunks = all_chunks
        self._revision += 1
        self._refresh_pdf_summaries()

    def _commit_manifest(self, manifest: dict[str, str]) -> None:
        self._ensure_dirs()
        _atomic_write_text(
            self.manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True),
        )
        self._manifest = dict(manifest)
        self._state_sig = self._current_state_sig()
        self._refresh_pdf_summaries()

    def _load_existing_entry(
        self,
        source: str,
    ) -> tuple[list[Chunk], np.ndarray, str | None] | None:
        safe_id = self._batch_pending.get(source) or self._manifest.get(source)
        if not safe_id:
            return None
        meta_path = self._safe_library_path(safe_id, ".json")
        vec_path = self._safe_library_path(safe_id, ".npy")
        if meta_path is None or vec_path is None:
            return None
        if not meta_path.exists() or not vec_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in meta["chunks"]]
        vectors = _normalize_vectors(np.load(vec_path))
        if len(chunks) != vectors.shape[0]:
            return None
        raw_sha = meta.get("sha256")
        return chunks, vectors, (str(raw_sha) if raw_sha else None)

    def _write_entry_and_commit(
        self,
        source: str,
        chunks: list[Chunk],
        vectors: np.ndarray,
        source_pdf_path: Path | None = None,
        pdf_sha256: str | None = None,
    ) -> int:
        safe_id = _make_safe_id(source)
        meta_path = self._safe_library_path(safe_id, ".json")
        vec_path = self._safe_library_path(safe_id, ".npy")
        stored_pdf_path = self._safe_files_path(safe_id, ".pdf")
        if meta_path is None or vec_path is None or stored_pdf_path is None:
            raise ValueError(f"Unsafe library identifier generated for: {source}")

        pages = sorted({chunk.page for chunk in chunks})
        meta: dict[str, object] = {
            "source": source,
            "pages": pages,
            "chunks": [asdict(chunk) for chunk in chunks],
        }
        if pdf_sha256:
            meta["sha256"] = pdf_sha256

        old_id = self._manifest.get(source)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2))
        _save_npy_atomic(vec_path, vectors)

        # Keep a streamed local PDF copy so Vision mode can render pages on demand.
        if source_pdf_path is not None and source_pdf_path.exists():
            _atomic_copy_file(source_pdf_path, stored_pdf_path)
        elif old_id is not None:
            old_pdf_path = self._safe_files_path(old_id, ".pdf")
            if old_pdf_path is not None and old_pdf_path.exists():
                _atomic_copy_file(old_pdf_path, stored_pdf_path)

        if self._batch_depth > 0:
            if source in self._batch_pending:
                self._batch_old_ids.append(self._batch_pending[source])
            self._batch_pending[source] = safe_id
            self._batch_staged_ids.append(safe_id)
            if old_id is not None and old_id != safe_id:
                self._batch_old_ids.append(old_id)
            return len(chunks)

        new_manifest = dict(self._manifest)
        new_manifest[source] = safe_id

        # Commit FAISS index + chunks.json BEFORE swapping manifest.json so readers never
        # observe a new manifest pointing at an old index.
        try:
            if (
                old_id is None
                and source not in self._manifest
                and self._index is not None
                and len(self._chunks) == self._index.ntotal
                and vectors.shape[1] == self._index.d
            ):
                self._append_to_index(chunks, vectors)
            else:
                self._rebuild_index(new_manifest)
            self._commit_manifest(new_manifest)
        except Exception:
            if safe_id not in set(self._manifest.values()):
                self._remove_library_files(safe_id)
            raise

        if old_id is not None and old_id != safe_id:
            self._remove_library_files(old_id)
        return len(chunks)

    def add_pdf(
        self,
        pdf_path: Path | str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        enable_ocr: bool = True,
        page_range: tuple[int, int] | None = None,
        ocr_scale: float = 1.5,
        ocr_progress_cb: ProgressCallback | None = None,
        stage_cb: Callable[[str], None] | None = None,
    ) -> int:
        """Ingest a PDF file (or merge a page range into an existing entry)."""
        path = Path(pdf_path)
        new_chunks = ingest_pdf(
            path,
            chunk_size=chunk_size,
            overlap=overlap,
            enable_ocr=enable_ocr,
            page_range=page_range,
            ocr_scale=ocr_scale,
            ocr_progress_cb=ocr_progress_cb,
        )
        if not new_chunks:
            return 0

        new_sha256 = _sha256_file(path)
        if stage_cb is not None:
            stage_cb("Building embeddings & saving index...")

        if page_range is None:
            return self.add_chunks(
                path.name,
                new_chunks,
                source_pdf_path=path,
                pdf_sha256=new_sha256,
            )

        # Compute embeddings outside the write lock so Windows LK_NBLCK never stalls other tabs.
        new_vectors = _normalize_vectors(self.embedder.embed([_embed_text(c) for c in new_chunks]))
        if new_vectors.shape[0] != len(new_chunks):
            raise ValueError("Embedder returned a different number of vectors than chunks")

        with self._write_lock():
            self.reload()
            self._ensure_dirs()

            existing = self._load_existing_entry(path.name)
            if existing is None:
                return self._write_entry_and_commit(
                    path.name,
                    new_chunks,
                    new_vectors,
                    source_pdf_path=path,
                    pdf_sha256=new_sha256,
                )

            old_chunks, old_vectors, old_sha256 = existing
            if old_sha256 and old_sha256 != new_sha256:
                raise ValueError(
                    f"Cannot merge page range into '{path.name}': the uploaded file differs "
                    "from the existing indexed copy. Remove the old file or index all pages."
                )

            kept_pairs = [
                (chunk, old_vectors[idx])
                for idx, chunk in enumerate(old_chunks)
                if not (page_range[0] <= chunk.page <= page_range[1])
            ]
            combined_pairs = kept_pairs + [
                (chunk, new_vectors[idx]) for idx, chunk in enumerate(new_chunks)
            ]
            combined_pairs.sort(key=lambda pair: _chunk_sort_key(pair[0]))
            merged_chunks = [pair[0] for pair in combined_pairs]
            merged_vectors = np.ascontiguousarray(
                np.vstack([pair[1] for pair in combined_pairs]),
                dtype=np.float32,
            )
            self._write_entry_and_commit(
                path.name,
                merged_chunks,
                merged_vectors,
                source_pdf_path=path,
                pdf_sha256=new_sha256,
            )
            return len(new_chunks)

    def add_chunks(
        self,
        source: str,
        chunks: list[Chunk],
        source_pdf_path: Path | None = None,
        pdf_sha256: str | None = None,
    ) -> int:
        """Atomically add or replace all chunks for a single PDF source.

        Returns 0 without deleting an existing entry when chunks is empty.
        """
        if not chunks:
            return 0

        texts = [_embed_text(chunk) for chunk in chunks]
        vectors = _normalize_vectors(self.embedder.embed(texts))
        if vectors.shape[0] != len(chunks):
            raise ValueError("Embedder returned a different number of vectors than chunks")

        with self._write_lock():
            self.reload()
            self._ensure_dirs()
            return self._write_entry_and_commit(
                source,
                chunks,
                vectors,
                source_pdf_path=source_pdf_path,
                pdf_sha256=pdf_sha256,
            )

    def delete_pdf(self, source: str) -> bool:
        """Remove a PDF and its vectors from the library and rebuild the index."""
        with self._write_lock():
            self.reload()
            if source not in self._manifest:
                return False

            new_manifest = dict(self._manifest)
            safe_id = new_manifest.pop(source)

            self._rebuild_index(new_manifest)
            self._commit_manifest(new_manifest)
            self._remove_library_files(safe_id)
            collections_path = self.data_dir / "collections.json"
            if collections_path.exists():
                from local_pdf_rag.sessions import CollectionStore

                CollectionStore(self.data_dir).remove_pdf(source)
            return True

    def list_pdfs(self) -> list[dict[str, str | int]]:
        """Return sorted summary entries for all indexed PDFs from in-memory metadata."""
        self.reload()
        return [dict(item) for item in self._pdf_summaries]

    def search(
        self,
        query: str,
        top_k: int = 5,
        sources: list[str] | None = None,
    ) -> list[SearchResult]:
        """Return top-k matching chunks ordered by cosine similarity."""
        self.reload()
        if (
            self._index is None
            or self._index.ntotal == 0
            or top_k <= 0
            or not query.strip()
        ):
            return []

        if sources is not None:
            allowed_sources = set(sources)
            if not allowed_sources:
                return []
            if allowed_sources >= set(self._manifest):
                allowed_sources = None
        else:
            allowed_sources = None

        if allowed_sources is not None:
            allowed_ids = [
                idx
                for src in allowed_sources
                for idx in self._source_indices.get(src, ())
            ]
            if not allowed_ids:
                return []
            query_vec = _normalize_vectors(self.embedder.embed([query]))
            k = min(top_k, len(allowed_ids))
            sel = faiss.IDSelectorBatch(np.asarray(allowed_ids, dtype=np.int64))
            params = faiss.SearchParameters(sel=sel)
            scores, indices = self._index.search(query_vec, k, params=params)
        else:
            query_vec = _normalize_vectors(self.embedder.embed([query]))
            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query_vec, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            chunk = self._chunks[int(idx)]
            results.append(SearchResult(chunk=chunk, score=float(score)))
            if len(results) >= top_k:
                break
        return results
