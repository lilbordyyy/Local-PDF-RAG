"""FastEmbed wrapper and persistent SQLite WAL/FTS5 + FAISS IndexIDMap2 store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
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

# Matches Unicode word tokens (including Greek/accents) and compound formulas (W_net, v^2, n-1).
TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:[._^/-][^\W_]+)*|[ΔδσΩαβγθλμπρτφωΣΠ∫√±≈≠≤≥]"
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

_FTS_TOKENCHARS = "._^/-ΔδσΩαβγθλμπρτφωΣΠ∫√±≈≠≤≥"
_SCHEMA_VERSION = "3"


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


def _build_fts_tokens(source: str, text: str) -> str:
    """Pre-tokenize chunk text + filename stem for SQLite FTS5 indexing."""
    return " ".join(tokenize(f"{Path(source).stem} {text}", remove_stopwords=True))


def _build_fts_match_query(query: str) -> str:
    """Build a strictly escaped FTS5 OR MATCH query safe for arbitrary punctuation."""
    tokens = tokenize(query, remove_stopwords=True) or tokenize(query)
    if not tokens:
        return ""
    unique_terms: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        escaped = token.replace('"', '""')
        unique_terms.append(f'"{escaped}"')
    return " OR ".join(unique_terms)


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
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source)
    stem = re.sub(r"\.{2,}", "_", stem).strip("._-") or "document"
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


@dataclass(frozen=True)
class _StagedDocument:
    """In-memory staged document awaiting batch commit."""

    source: str
    safe_id: str
    chunks: list[Chunk]
    vectors: np.ndarray
    sha256: str | None
    is_partial: bool = False


class VectorStore:
    """Persistent SQLite WAL + FTS5 and FAISS IndexIDMap2 store."""

    def __init__(self, data_dir: Path | str = "data", embedder: Embedder | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.library_dir = self.data_dir / "library"
        self.files_dir = self.data_dir / "files"
        self.index_dir = self.data_dir / "index"
        self.manifest_path = self.library_dir / "manifest.json"
        self.faiss_index_path = self.index_dir / "faiss.index"
        self.chunks_path = self.index_dir / "chunks.json"
        self.meta_path = self.index_dir / "meta.json"
        self.db_path = self.index_dir / "library.db"
        self.lock_path = self.data_dir / ".store.lock"
        self.embedder: Embedder = embedder or FastEmbedEmbedder()

        self._manifest: dict[str, str] = {}
        self._index: faiss.IndexIDMap2 | None = None
        self._pdf_summaries: list[dict[str, str | int]] = []
        self._chunk_count: int = 0
        self._revision: int = 0
        self._state_sig: tuple[tuple[int, int] | None, ...] = ()
        self._thread_lock = threading.RLock()
        self._lock_depth: int = 0
        self._batch_depth: int = 0
        self._batch_pending: dict[str, _StagedDocument] = {}
        self._batch_staged_ids: list[str] = []
        self._batch_old_ids: list[str] = []
        self.last_add_skipped: bool = False

        self._load()

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Read-only view of all indexed chunks queried from SQLite."""
        with self._thread_lock:
            self.reload()
            if (
                self._chunk_count == 0
                or not self.db_path.exists()
                or self.db_path.stat().st_size == 0
            ):
                return ()
            with self._db_connect(readonly=True) as conn:
                rows = conn.execute(
                    "SELECT chunk_id, source, page, text FROM chunks ORDER BY source, page, id"
                ).fetchall()
            return tuple(Chunk(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows)

    @property
    def revision(self) -> int:
        """Monotonic counter bumped whenever the index changes."""
        return self._revision

    @contextmanager
    def _write_lock(self):
        """Cross-platform advisory lock keeping SQLite and FAISS index writes atomic."""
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
                                time.sleep(0.05)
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
        with self._thread_lock:
            self.reload()
            safe_id = self._manifest.get(source)
            if not safe_id:
                return None
            pdf_path = self._safe_files_path(safe_id, ".pdf")
            if pdf_path is None or not pdf_path.exists():
                return None
            return pdf_path

    def _ensure_dirs(self) -> None:
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _db_connect(self, *, readonly: bool = False):
        """Open and deterministically close a SQLite WAL connection (safe on Windows)."""
        if not readonly:
            self.index_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 30000")
            if not readonly:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            if not readonly:
                conn.commit()
        except BaseException:
            if not readonly:
                conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_documents_columns(self, conn: sqlite3.Connection) -> None:
        cols = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if cols and "is_partial" not in cols:
            conn.execute(
                "ALTER TABLE documents ADD COLUMN is_partial INTEGER NOT NULL DEFAULT 0"
            )

    def _init_db(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                source TEXT PRIMARY KEY,
                safe_id TEXT NOT NULL,
                sha256 TEXT,
                pages INTEGER NOT NULL DEFAULT 0,
                is_partial INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
                page INTEGER NOT NULL,
                text TEXT NOT NULL,
                fts_tokens TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chunks_source_page_idx ON chunks(source, page);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                fts_tokens,
                content='chunks',
                content_rowid='id',
                tokenize="unicode61 tokenchars '{_FTS_TOKENCHARS}'"
            );
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, fts_tokens)
                VALUES (new.id, new.fts_tokens);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, fts_tokens)
                VALUES ('delete', old.id, old.fts_tokens);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF fts_tokens ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, fts_tokens)
                VALUES ('delete', old.id, old.fts_tokens);
                INSERT INTO chunks_fts(rowid, fts_tokens)
                VALUES (new.id, new.fts_tokens);
            END;
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (_SCHEMA_VERSION,),
        )
        self._ensure_documents_columns(conn)

    def _wal_path(self) -> Path:
        return Path(f"{self.db_path}-wal")

    def _current_state_sig(self) -> tuple[tuple[int, int] | None, ...]:
        return (
            _file_sig(self.db_path),
            _file_sig(self._wal_path()),
            _file_sig(self.faiss_index_path),
            _file_sig(self.manifest_path),
            _file_sig(self.meta_path),
        )

    def _read_legacy_manifest_dict(self) -> dict[str, str]:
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

    def _read_legacy_embedding_model(self) -> str | None:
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

    def _check_embedding_model(self, stored_model: str | None) -> None:
        if not self._manifest:
            return
        expected_model = getattr(self.embedder, "model_name", None)
        if not expected_model:
            return
        if stored_model != expected_model:
            raise EmbeddingModelMismatchError(
                f"Existing library was indexed with '{stored_model or 'unknown (v1.x)'}', "
                f"but active embedder is '{expected_model}'. "
                "Re-index your PDFs (or remove data\\) before searching."
            )

    def _migrate_legacy_store_if_needed(self) -> bool:
        """Auto-migrate a legacy v2.0.x JSON/npy store into SQLite + IndexIDMap2 once."""
        if not self.manifest_path.exists() or self.db_path.exists():
            return False

        legacy_manifest = self._read_legacy_manifest_dict()
        legacy_model = self._read_legacy_embedding_model()
        expected_model = getattr(self.embedder, "model_name", None)
        if legacy_manifest and expected_model and legacy_model != expected_model:
            raise EmbeddingModelMismatchError(
                f"Existing library was indexed with '{legacy_model or 'unknown (v1.x)'}', "
                f"but active embedder is '{expected_model}'. "
                "Re-index your PDFs (or remove data\\) before searching."
            )

        if not legacy_manifest:
            return False

        with self._write_lock():
            if self.db_path.exists():
                return False
            self._ensure_dirs()
            with self._db_connect() as conn:
                self._init_db(conn)
                if legacy_model:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                        (legacy_model,),
                    )
                for source in sorted(legacy_manifest):
                    safe_id = legacy_manifest[source]
                    meta_path = self._safe_library_path(safe_id, ".json")
                    vec_path = self._safe_library_path(safe_id, ".npy")
                    if meta_path is None or vec_path is None:
                        continue
                    if not meta_path.exists() or not vec_path.exists():
                        continue
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        doc_chunks = [Chunk(**item) for item in meta["chunks"]]
                        vectors = _normalize_vectors(np.load(vec_path))
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                        continue
                    if len(doc_chunks) != vectors.shape[0] or not doc_chunks:
                        continue
                    sha256 = str(meta.get("sha256") or "") or None
                    pages = len({chunk.page for chunk in doc_chunks})
                    conn.execute(
                        "INSERT OR REPLACE INTO documents(source, safe_id, sha256, pages) "
                        "VALUES (?, ?, ?, ?)",
                        (source, safe_id, sha256, pages),
                    )
                    conn.executemany(
                        "INSERT INTO chunks "
                        "(chunk_id, source, page, text, fts_tokens, embedding) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (
                                chunk.chunk_id,
                                source,
                                chunk.page,
                                chunk.text,
                                _build_fts_tokens(source, chunk.text),
                                np.ascontiguousarray(vector, dtype=np.float32).tobytes(),
                            )
                            for chunk, vector in zip(doc_chunks, vectors, strict=False)
                        ],
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('migrated_legacy', '1')"
                )
            self._rebuild_index()
        return True

    def reload(self, force: bool = False) -> bool:
        """Reload lightweight store metadata and FAISS index if disk state changed."""
        with self._thread_lock:
            sig = self._current_state_sig()
            if not force and sig == self._state_sig:
                return False
            self._load()
            return True

    def _load(self) -> None:
        """Load lightweight document summaries and FAISS IndexIDMap2 without loading chunk text."""
        with self._thread_lock:
            self._migrate_legacy_store_if_needed()

            new_manifest: dict[str, str] = {}
            new_summaries: list[dict[str, str | int]] = []
            new_chunk_count = 0
            new_index: faiss.IndexIDMap2 | None = None
            stored_model: str | None = None

            if not self.db_path.exists() or self.db_path.stat().st_size == 0:
                self._manifest = new_manifest
                self._pdf_summaries = new_summaries
                self._chunk_count = new_chunk_count
                self._index = new_index
                self._revision += 1
                self._state_sig = self._current_state_sig()
                return

            with self._db_connect(readonly=True) as conn:
                has_docs_table = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
                    ).fetchone()
                    is not None
                )
                if not has_docs_table:
                    self._manifest = new_manifest
                    self._pdf_summaries = new_summaries
                    self._chunk_count = new_chunk_count
                    self._index = new_index
                    self._revision += 1
                    self._state_sig = self._current_state_sig()
                    return
                doc_rows = conn.execute(
                    "SELECT d.source, d.safe_id, d.pages, COUNT(c.id) "
                    "FROM documents d LEFT JOIN chunks c ON c.source = d.source "
                    "GROUP BY d.source ORDER BY d.source"
                ).fetchall()
                meta_rows = conn.execute("SELECT key, value FROM meta").fetchall()
                chunk_id_rows = conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()

            meta_map = {str(k): str(v) for k, v in meta_rows}
            stored_model = meta_map.get("embedding_model") or self._read_legacy_embedding_model()
            db_ids = np.asarray([int(r[0]) for r in chunk_id_rows], dtype=np.int64)
            new_chunk_count = int(db_ids.size)

            for source, safe_id, pages, chunk_cnt in doc_rows:
                src_str = str(source)
                safe_str = str(safe_id)
                if not SAFE_ID_PATTERN.match(safe_str) or ".." in safe_str:
                    continue
                new_manifest[src_str] = safe_str
                if int(chunk_cnt) > 0:
                    new_summaries.append(
                        {
                            "source": src_str,
                            "chunks": int(chunk_cnt),
                            "pages": int(pages),
                        }
                    )

            self._manifest = new_manifest
            self._pdf_summaries = new_summaries
            self._chunk_count = new_chunk_count
            self._check_embedding_model(stored_model)

            needs_rebuild = False
            if new_chunk_count > 0:
                if self.faiss_index_path.exists():
                    try:
                        raw_bytes = self.faiss_index_path.read_bytes()
                        if raw_bytes:
                            loaded = faiss.deserialize_index(
                                np.frombuffer(raw_bytes, dtype=np.uint8)
                            )
                            if isinstance(loaded, faiss.IndexIDMap2):
                                new_index = loaded
                            else:
                                needs_rebuild = True
                        else:
                            needs_rebuild = True
                    except (ValueError, RuntimeError, OSError):
                        new_index = None
                        needs_rebuild = True
                else:
                    needs_rebuild = True

                if new_index is not None:
                    if new_index.ntotal != new_chunk_count:
                        needs_rebuild = True
                    else:
                        faiss_ids = np.sort(faiss.vector_to_array(new_index.id_map))
                        if not np.array_equal(faiss_ids, db_ids):
                            needs_rebuild = True

            self._index = new_index
            if needs_rebuild:
                with self._write_lock():
                    self._rebuild_index()
            else:
                self._revision += 1

            self._state_sig = self._current_state_sig()

    def _remove_pdf_file(self, safe_id: str) -> None:
        pdf_path = self._safe_files_path(safe_id, ".pdf")
        if pdf_path is not None and pdf_path.exists():
            pdf_path.unlink(missing_ok=True)

    def _persist_index(self, index: faiss.IndexIDMap2) -> None:
        """Atomically persist the FAISS IndexIDMap2 file."""
        serialized = faiss.serialize_index(index).tobytes()
        _atomic_write_bytes(self.faiss_index_path, serialized)

    def _rebuild_index(self) -> None:
        """Rebuild and persist FAISS IndexIDMap2 from SQLite chunk embedding BLOBs."""
        self._ensure_dirs()
        if not self.db_path.exists():
            self._index = None
            self._chunk_count = 0
            self._revision += 1
            return

        with self._db_connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id"
            ).fetchall()

        if not rows:
            self._index = None
            self._chunk_count = 0
            if self.faiss_index_path.exists():
                self.faiss_index_path.unlink(missing_ok=True)
            self._revision += 1
            self._state_sig = self._current_state_sig()
            return

        ids = np.asarray([int(r[0]) for r in rows], dtype=np.int64)
        vec_list = [np.frombuffer(r[1], dtype=np.float32) for r in rows]
        matrix = np.ascontiguousarray(np.vstack(vec_list), dtype=np.float32)
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(matrix.shape[1]))
        index.add_with_ids(matrix, ids)
        self._persist_index(index)
        self._index = index
        self._chunk_count = len(rows)
        self._revision += 1
        self._state_sig = self._current_state_sig()

    def _refresh_summaries_from_conn(self, conn: sqlite3.Connection) -> None:
        doc_rows = conn.execute(
            "SELECT d.source, d.safe_id, d.pages, COUNT(c.id) "
            "FROM documents d LEFT JOIN chunks c ON c.source = d.source "
            "GROUP BY d.source ORDER BY d.source"
        ).fetchall()
        chunk_count_row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        self._manifest = {}
        self._pdf_summaries = []
        for source, safe_id, pages, chunk_cnt in doc_rows:
            src_str = str(source)
            self._manifest[src_str] = str(safe_id)
            if int(chunk_cnt) > 0:
                self._pdf_summaries.append(
                    {"source": src_str, "chunks": int(chunk_cnt), "pages": int(pages)}
                )
        self._chunk_count = int(chunk_count_row[0]) if chunk_count_row else 0

    def _apply_documents(self, staged_docs: list[_StagedDocument]) -> list[str]:
        """Commit one or more documents in one SQLite transaction + one FAISS write."""
        old_index_bytes = (
            self.faiss_index_path.read_bytes() if self.faiss_index_path.exists() else None
        )
        old_index = self._index
        old_manifest = dict(self._manifest)
        old_summaries = list(self._pdf_summaries)
        old_chunk_count = self._chunk_count
        retired_safe_ids: list[str] = []

        self._ensure_dirs()
        try:
            with self._db_connect() as conn:
                self._init_db(conn)
                embed_model = getattr(self.embedder, "model_name", None)
                if embed_model:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
                        (str(embed_model),),
                    )

                ids_to_remove: list[int] = []
                new_vectors_blocks: list[np.ndarray] = []
                new_id_blocks: list[np.ndarray] = []

                for doc in staged_docs:
                    if len(doc.chunks) != doc.vectors.shape[0]:
                        raise ValueError(f"Chunk/vector count mismatch for {doc.source}")
                    existing_row = conn.execute(
                        "SELECT safe_id FROM documents WHERE source = ?",
                        (doc.source,),
                    ).fetchone()
                    if existing_row is not None and str(existing_row[0]) != doc.safe_id:
                        retired_safe_ids.append(str(existing_row[0]))

                    old_ids = [
                        int(r[0])
                        for r in conn.execute(
                            "SELECT id FROM chunks WHERE source = ?", (doc.source,)
                        )
                    ]
                    ids_to_remove.extend(old_ids)

                    conn.execute("DELETE FROM documents WHERE source = ?", (doc.source,))
                    conn.execute(
                        "INSERT INTO documents(source, safe_id, sha256, pages, is_partial) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            doc.source,
                            doc.safe_id,
                            doc.sha256,
                            len({chunk.page for chunk in doc.chunks}),
                            1 if doc.is_partial else 0,
                        ),
                    )
                    inserted_ids: list[int] = []
                    for chunk, vector in zip(doc.chunks, doc.vectors, strict=False):
                        vec_f32 = np.ascontiguousarray(vector, dtype=np.float32)
                        cursor = conn.execute(
                            "INSERT INTO chunks "
                            "(chunk_id, source, page, text, fts_tokens, embedding) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                chunk.chunk_id,
                                doc.source,
                                chunk.page,
                                chunk.text,
                                _build_fts_tokens(doc.source, chunk.text),
                                vec_f32.tobytes(),
                            ),
                        )
                        inserted_ids.append(int(cursor.lastrowid))
                    new_vectors_blocks.append(np.ascontiguousarray(doc.vectors, dtype=np.float32))
                    new_id_blocks.append(np.asarray(inserted_ids, dtype=np.int64))

                combined_vecs = np.ascontiguousarray(
                    np.vstack(new_vectors_blocks), dtype=np.float32
                )
                combined_ids = np.concatenate(new_id_blocks)
                dim = combined_vecs.shape[1]
                total_rows = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

                if self._index is None or self._index.d != dim:
                    if total_rows > len(combined_ids):
                        all_rows = conn.execute(
                            "SELECT id, embedding FROM chunks ORDER BY id"
                        ).fetchall()
                        all_ids = np.asarray([int(r[0]) for r in all_rows], dtype=np.int64)
                        all_vecs = np.ascontiguousarray(
                            np.vstack(
                                [np.frombuffer(r[1], dtype=np.float32) for r in all_rows]
                            ),
                            dtype=np.float32,
                        )
                        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(all_vecs.shape[1]))
                        self._index.add_with_ids(all_vecs, all_ids)
                    else:
                        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
                        self._index.add_with_ids(combined_vecs, combined_ids)
                else:
                    if ids_to_remove:
                        self._index.remove_ids(np.asarray(ids_to_remove, dtype=np.int64))
                    self._index.add_with_ids(combined_vecs, combined_ids)
                self._persist_index(self._index)
                self._refresh_summaries_from_conn(conn)
        except BaseException:
            if old_index_bytes is not None:
                _atomic_write_bytes(self.faiss_index_path, old_index_bytes)
                try:
                    self._index = faiss.deserialize_index(
                        np.frombuffer(old_index_bytes, dtype=np.uint8)
                    )
                except (ValueError, RuntimeError):
                    self._index = old_index
            else:
                if self.faiss_index_path.exists():
                    self.faiss_index_path.unlink(missing_ok=True)
                self._index = None
            self._manifest = old_manifest
            self._pdf_summaries = old_summaries
            self._chunk_count = old_chunk_count
            self._state_sig = self._current_state_sig()
            raise

        self._revision += 1
        self._state_sig = self._current_state_sig()
        return retired_safe_ids

    @contextmanager
    def batch(self):
        """Defer SQLite commit and FAISS index persistence until the outer block exits."""
        self._batch_depth += 1
        try:
            yield
        except BaseException:
            if self._batch_depth == 1:
                self._batch_pending.clear()
                self._batch_old_ids.clear()
                active_ids = set(self._manifest.values())
                for pending_id in self._batch_staged_ids:
                    if pending_id not in active_ids:
                        self._remove_pdf_file(pending_id)
                self._batch_staged_ids.clear()
            raise
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                pending = list(self._batch_pending.values())
                old_ids = list(self._batch_old_ids)
                self._batch_pending.clear()
                self._batch_old_ids.clear()
                if pending:
                    try:
                        with self._write_lock():
                            self.reload()
                            retired = self._apply_documents(pending)
                            active_ids = set(self._manifest.values())
                            for stale_id in (*old_ids, *retired, *self._batch_staged_ids):
                                if stale_id not in active_ids:
                                    self._remove_pdf_file(stale_id)
                        self._batch_staged_ids.clear()
                    except BaseException:
                        active_ids = set(self._manifest.values())
                        for pending_id in self._batch_staged_ids:
                            if pending_id not in active_ids:
                                self._remove_pdf_file(pending_id)
                        self._batch_staged_ids.clear()
                        raise

    def _load_existing_entry(
        self,
        source: str,
    ) -> tuple[list[Chunk], np.ndarray, str | None] | None:
        staged = self._batch_pending.get(source)
        if staged is not None:
            return staged.chunks, staged.vectors, staged.sha256
        if not self.db_path.exists():
            return None
        with self._db_connect(readonly=True) as conn:
            doc_row = conn.execute(
                "SELECT sha256 FROM documents WHERE source = ?", (source,)
            ).fetchone()
            if doc_row is None:
                return None
            rows = conn.execute(
                "SELECT chunk_id, source, page, text, embedding "
                "FROM chunks WHERE source = ? ORDER BY page, id",
                (source,),
            ).fetchall()
        if not rows:
            return None
        chunks = [Chunk(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows]
        vectors = _normalize_vectors(
            np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
        )
        raw_sha = doc_row[0]
        return chunks, vectors, (str(raw_sha) if raw_sha else None)

    def _stage_or_commit(
        self,
        source: str,
        chunks: list[Chunk],
        vectors: np.ndarray,
        source_pdf_path: Path | None = None,
        pdf_sha256: str | None = None,
        is_partial: bool = False,
    ) -> int:
        safe_id = _make_safe_id(source)
        stored_pdf_path = self._safe_files_path(safe_id, ".pdf")
        if stored_pdf_path is None:
            raise ValueError(f"Unsafe library identifier generated for: {source}")

        old_id = self._manifest.get(source)
        # Keep a streamed local PDF copy so Vision mode and citation previews render on demand.
        if source_pdf_path is not None and source_pdf_path.exists():
            _atomic_copy_file(source_pdf_path, stored_pdf_path)
        elif old_id is not None:
            old_pdf_path = self._safe_files_path(old_id, ".pdf")
            if old_pdf_path is not None and old_pdf_path.exists():
                _atomic_copy_file(old_pdf_path, stored_pdf_path)

        staged = _StagedDocument(
            source=source,
            safe_id=safe_id,
            chunks=chunks,
            vectors=vectors,
            sha256=pdf_sha256,
            is_partial=is_partial,
        )

        if self._batch_depth > 0:
            if source in self._batch_pending:
                self._batch_old_ids.append(self._batch_pending[source].safe_id)
            self._batch_pending[source] = staged
            self._batch_staged_ids.append(safe_id)
            if old_id is not None and old_id != safe_id:
                self._batch_old_ids.append(old_id)
            return len(chunks)

        try:
            retired = self._apply_documents([staged])
        except BaseException:
            if safe_id not in set(self._manifest.values()):
                self._remove_pdf_file(safe_id)
            raise

        active_ids = set(self._manifest.values())
        for stale_id in (*retired, *( [old_id] if old_id else [] )):
            if stale_id not in active_ids:
                self._remove_pdf_file(stale_id)
        return len(chunks)

    def is_pdf_unchanged(self, pdf_path: Path | str) -> bool:
        """Return True when pdf_path matches a full (non-partial) indexed SHA-256."""
        path = Path(pdf_path)
        if not path.is_file():
            return False
        with self._thread_lock:
            self.reload()
            if path.name not in self._manifest or not self.db_path.exists():
                return False
            digest = _sha256_file(path)
            with self._db_connect(readonly=True) as conn:
                self._ensure_documents_columns(conn)
                row = conn.execute(
                    "SELECT sha256, is_partial FROM documents WHERE source = ?",
                    (path.name,),
                ).fetchone()
            return row is not None and row[0] == digest and int(row[1] or 0) == 0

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
        force: bool = False,
    ) -> int:
        """Ingest a PDF file (or merge a page range into an existing entry)."""
        self.last_add_skipped = False
        path = Path(pdf_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        new_sha256 = _sha256_file(path)
        if page_range is None and not force:
            with self._thread_lock:
                self.reload()
                staged = self._batch_pending.get(path.name)
                if staged is not None and staged.sha256 == new_sha256 and not staged.is_partial:
                    self.last_add_skipped = True
                    return 0
                if path.name in self._manifest and self.db_path.exists():
                    with self._db_connect(readonly=True) as conn:
                        self._ensure_documents_columns(conn)
                        row = conn.execute(
                            "SELECT sha256, is_partial FROM documents WHERE source = ?",
                            (path.name,),
                        ).fetchone()
                    if row is not None and row[0] == new_sha256 and int(row[1] or 0) == 0:
                        self.last_add_skipped = True
                        return 0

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
                return self._stage_or_commit(
                    path.name,
                    new_chunks,
                    new_vectors,
                    source_pdf_path=path,
                    pdf_sha256=new_sha256,
                    is_partial=True,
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
            self._stage_or_commit(
                path.name,
                merged_chunks,
                merged_vectors,
                source_pdf_path=path,
                pdf_sha256=new_sha256,
                is_partial=True,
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
            return self._stage_or_commit(
                source,
                chunks,
                vectors,
                source_pdf_path=source_pdf_path,
                pdf_sha256=pdf_sha256,
            )

    def delete_pdf(self, source: str) -> bool:
        """Remove a PDF in O(deleted) using IndexIDMap2.remove_ids() and SQLite CASCADE."""
        with self._write_lock():
            self.reload()
            if source not in self._manifest or not self.db_path.exists():
                return False

            safe_id = self._manifest[source]
            old_index_bytes = (
                self.faiss_index_path.read_bytes() if self.faiss_index_path.exists() else None
            )
            old_index = self._index
            old_manifest = dict(self._manifest)
            old_summaries = list(self._pdf_summaries)
            old_chunk_count = self._chunk_count

            try:
                with self._db_connect() as conn:
                    old_ids = [
                        int(r[0])
                        for r in conn.execute(
                            "SELECT id FROM chunks WHERE source = ?", (source,)
                        )
                    ]
                    conn.execute("DELETE FROM documents WHERE source = ?", (source,))
                    if self._index is not None and old_ids:
                        self._index.remove_ids(np.asarray(old_ids, dtype=np.int64))
                    if self._index is None or self._index.ntotal == 0:
                        self._index = None
                        if self.faiss_index_path.exists():
                            self.faiss_index_path.unlink(missing_ok=True)
                    else:
                        self._persist_index(self._index)
                    self._refresh_summaries_from_conn(conn)
            except BaseException:
                if old_index_bytes is not None:
                    _atomic_write_bytes(self.faiss_index_path, old_index_bytes)
                    try:
                        self._index = faiss.deserialize_index(
                            np.frombuffer(old_index_bytes, dtype=np.uint8)
                        )
                    except (ValueError, RuntimeError):
                        self._index = old_index
                else:
                    self._index = old_index
                self._manifest = old_manifest
                self._pdf_summaries = old_summaries
                self._chunk_count = old_chunk_count
                self._state_sig = self._current_state_sig()
                raise

            self._remove_pdf_file(safe_id)
            collections_path = self.data_dir / "collections.json"
            if collections_path.exists():
                from local_pdf_rag.sessions import CollectionStore

                CollectionStore(self.data_dir).remove_pdf(source)
            self._revision += 1
            self._state_sig = self._current_state_sig()
            return True

    def list_pdfs(self) -> list[dict[str, str | int]]:
        """Return sorted summary entries for all indexed PDFs from in-memory metadata."""
        with self._thread_lock:
            self.reload()
            return [dict(item) for item in self._pdf_summaries]

    def search_bm25(
        self,
        query: str,
        top_k: int = 20,
        sources: list[str] | None = None,
    ) -> list[Chunk]:
        """Rank chunks via SQLite FTS5 BM25 with optional SQL source filtering."""
        with self._thread_lock:
            self.reload()
            if (
                top_k <= 0
                or not query.strip()
                or not self.db_path.exists()
                or self._chunk_count == 0
            ):
                return []
            if sources is not None and len(sources) == 0:
                return []

            match_query = _build_fts_match_query(query)
            if not match_query:
                return []

            if sources is None:
                sql = (
                    "WITH hits AS ("
                    "SELECT rowid, bm25(chunks_fts) AS score "
                    "FROM chunks_fts "
                    "WHERE chunks_fts MATCH ? "
                    "ORDER BY score, rowid "
                    "LIMIT ?"
                    ") "
                    "SELECT c.chunk_id, c.source, c.page, c.text "
                    "FROM hits "
                    "JOIN chunks c ON c.id = hits.rowid "
                    "ORDER BY hits.score, c.id"
                )
                params: list[object] = [match_query, top_k]
            else:
                unique_sources = sorted(set(sources))
                placeholders = ",".join("?" for _ in unique_sources)
                sql = (
                    "SELECT c.chunk_id, c.source, c.page, c.text "
                    "FROM chunks_fts "
                    "JOIN chunks c ON c.id = chunks_fts.rowid "
                    f"WHERE chunks_fts MATCH ? AND c.source IN ({placeholders}) "
                    "ORDER BY bm25(chunks_fts), c.id LIMIT ?"
                )
                params = [match_query, *unique_sources, top_k]

            with self._db_connect(readonly=True) as conn:
                try:
                    rows = conn.execute(sql, params).fetchall()
                except sqlite3.OperationalError:
                    return []
            return [Chunk(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows]

    def search(
        self,
        query: str,
        top_k: int = 5,
        sources: list[str] | None = None,
    ) -> list[SearchResult]:
        """Return top-k matching chunks ordered by cosine similarity."""
        with self._thread_lock:
            self.reload()
            if (
                self._index is None
                or self._index.ntotal == 0
                or top_k <= 0
                or not query.strip()
                or not self.db_path.exists()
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

            prev_omp_threads: int | None = None
            use_single_thread = (
                self._index.ntotal < 25_000
                and hasattr(faiss, "omp_get_max_threads")
                and hasattr(faiss, "omp_set_num_threads")
            )
            if use_single_thread:
                prev_omp_threads = int(faiss.omp_get_max_threads())
                if prev_omp_threads > 1:
                    faiss.omp_set_num_threads(1)
                else:
                    prev_omp_threads = None
            try:
                if allowed_sources is not None:
                    sorted_sources = sorted(allowed_sources)
                    placeholders = ",".join("?" for _ in sorted_sources)
                    with self._db_connect(readonly=True) as conn:
                        id_rows = conn.execute(
                            f"SELECT id FROM chunks WHERE source IN ({placeholders})",
                            sorted_sources,
                        ).fetchall()
                    allowed_ids = [int(r[0]) for r in id_rows]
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
            finally:
                if prev_omp_threads is not None:
                    faiss.omp_set_num_threads(prev_omp_threads)

            ordered_hits: list[tuple[int, float]] = [
                (int(idx), float(score))
                for score, idx in zip(scores[0], indices[0], strict=False)
                if idx >= 0
            ][:top_k]
            if not ordered_hits:
                return []

            hit_ids = [hit_id for hit_id, _ in ordered_hits]
            placeholders = ",".join("?" for _ in hit_ids)
            with self._db_connect(readonly=True) as conn:
                chunk_rows = conn.execute(
                    f"SELECT id, chunk_id, source, page, text FROM chunks "
                    f"WHERE id IN ({placeholders})",
                    hit_ids,
                ).fetchall()
            chunk_by_id = {
                int(r[0]): Chunk(str(r[1]), str(r[2]), int(r[3]), str(r[4]))
                for r in chunk_rows
            }
            return [
                SearchResult(chunk=chunk_by_id[hit_id], score=score)
                for hit_id, score in ordered_hits
                if hit_id in chunk_by_id
            ]
