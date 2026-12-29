"""Persistent chat sessions, named PDF collections, and Markdown note export."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
COLLECTION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MD_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]*)\)")
_MD_IMAGE_REFERENCE_PATTERN = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")
_MD_LINK_SCHEME_PATTERN = re.compile(
    r"\[([^\]]+)\]\(\s*(?:<[^>\r\n]+>|(?:[A-Za-z][A-Za-z0-9+.-]*:|//)[^)]+)\s*\)",
    re.IGNORECASE,
)
_MD_LINK_REFERENCE_PATTERN = re.compile(r"(?m)^[ \t]*\[[^\]]+\]:\s*\S+.*(?:\r?\n|$)")
_ANGLE_AUTOLINK_PATTERN = re.compile(
    r"<(?:https?|ftp|file|javascript|data|vbscript|mailto):[^>]+>",
    re.IGNORECASE,
)
_RAW_HTML_BLOCK_PATTERN = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_RAW_HTML_TAG_PATTERN = re.compile(
    r"</?\s*(?:img|a|iframe|script|style|svg|object|embed|meta|link|form|base)\b[^>]*>",
    re.IGNORECASE,
)
_DETAILS_TAG_PATTERN = re.compile(r"</?\s*details\b[^>]*>", re.IGNORECASE)


def sanitize_markdown_output(text: str) -> str:
    """Neutralize Markdown images, external/scheme links, and unsafe HTML tags."""
    cleaned = _MD_IMAGE_PATTERN.sub(lambda m: f"[image: {m.group(1) or 'omitted'}]", text)
    cleaned = _MD_IMAGE_REFERENCE_PATTERN.sub(
        lambda m: f"[image: {m.group(1) or 'omitted'}]", cleaned
    )
    cleaned = _MD_LINK_REFERENCE_PATTERN.sub("", cleaned)
    cleaned = _MD_LINK_SCHEME_PATTERN.sub(lambda m: m.group(1), cleaned)
    cleaned = _ANGLE_AUTOLINK_PATTERN.sub("[link omitted]", cleaned)
    cleaned = _RAW_HTML_BLOCK_PATTERN.sub("", cleaned)
    return _RAW_HTML_TAG_PATTERN.sub("", cleaned)


def validate_safe_id(value: str, label: str = "ID") -> str:
    """Return a strict filesystem-safe identifier or raise ValueError."""
    safe = str(value).strip()
    if (
        not safe
        or len(safe) > 120
        or not SAFE_ID_PATTERN.match(safe)
        or ".." in safe
        or safe in {".", ".."}
        or Path(safe).stem.upper() in _WINDOWS_RESERVED_STEMS
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return safe


def validate_collection_name(value: str) -> str:
    """Return a normalized, traversal-safe collection name or raise ValueError."""
    cleaned = " ".join(str(value).split())
    if (
        not cleaned
        or len(cleaned) > 80
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or not COLLECTION_NAME_PATTERN.match(cleaned)
    ):
        raise ValueError(
            f"Invalid collection name: {value!r}. "
            "Use letters, numbers, spaces, dots, hyphens, or underscores."
        )
    return cleaned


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


def _atomic_write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        _replace_with_retry(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def strip_png_data(value: object) -> object:
    """Remove raw PNG/image/bytes payloads from a session structure recursively."""
    if isinstance(value, dict):
        cleaned: dict[str, object] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if (
                isinstance(item, (bytes, bytearray, memoryview))
                or lowered in {"thumb", "png", "png_bytes", "image", "thumbnail"}
                or "png" in lowered
                or "thumbnail" in lowered
            ):
                continue
            cleaned[key] = strip_png_data(item)
        return cleaned
    if isinstance(value, list):
        return [
            strip_png_data(item)
            for item in value
            if not isinstance(item, (bytes, bytearray, memoryview))
        ]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    return value


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def auto_title(question: str) -> str:
    """Derive a concise session title from the first user question."""
    words = " ".join(str(question).split())
    title = words[:60].rstrip(" .,-")
    return title or "New chat"


class SessionStore:
    """Store JSON chat sessions atomically under data/sessions/."""

    def __init__(self, data_dir: Path | str = "data") -> None:
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.index_path = self.data_dir / "sessions_index.json"

    @staticmethod
    def _summary_from_session(raw: dict, session_id: str) -> dict:
        return {
            "id": session_id,
            "title": str(raw.get("title") or "New chat").strip() or "New chat",
            "created_at": str(raw.get("created_at") or ""),
            "updated_at": str(raw.get("updated_at") or raw.get("created_at") or ""),
        }

    def _dir_sig(self) -> tuple[int, int]:
        if not self.sessions_dir.exists():
            return (0, 0)
        count = 0
        max_mtime_ns = 0
        with os.scandir(self.sessions_dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or not entry.is_file():
                    continue
                count += 1
                mtime_ns = entry.stat().st_mtime_ns
                if mtime_ns > max_mtime_ns:
                    max_mtime_ns = mtime_ns
        return (count, max_mtime_ns)

    def _read_index(self) -> list[dict] | None:
        if not self.index_path.exists():
            return None
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        sig = self._dir_sig()
        if raw.get("count") != sig[0] or raw.get("max_mtime_ns") != sig[1]:
            return None
        items = raw.get("sessions")
        if not isinstance(items, list) or len(items) != sig[0]:
            return None
        return [item for item in items if isinstance(item, dict) and "id" in item]

    def _write_index(self, summaries: list[dict]) -> None:
        ordered = sorted(
            summaries,
            key=lambda item: (
                str(item.get("updated_at") or item.get("created_at") or ""),
                str(item.get("id") or ""),
            ),
            reverse=True,
        )
        sig = self._dir_sig()
        payload = {
            "count": sig[0],
            "max_mtime_ns": sig[1],
            "sessions": ordered,
        }
        _atomic_write_json(self.index_path, payload)

    def _path(self, session_id: str) -> Path:
        safe_id = validate_safe_id(session_id, "session ID")
        base_dir = self.sessions_dir.resolve()
        candidate = (base_dir / f"{safe_id}.json").resolve()
        if candidate.parent != base_dir:
            raise ValueError(f"Invalid session ID: {session_id!r}")
        return candidate

    def create(self, title: str = "New chat") -> dict:
        session_id = uuid4().hex
        now = _utc_timestamp()
        session = {
            "id": session_id,
            "title": str(title).strip() or "New chat",
            "created_at": now,
            "updated_at": now,
            "active_sources": [],
            "turns": [],
        }
        self.save(session)
        return session

    def save(self, session: dict) -> Path:
        payload = strip_png_data(session)
        if not isinstance(payload, dict):
            raise ValueError("Session must be a JSON object")
        session_id = validate_safe_id(str(payload.get("id") or ""), "session ID")
        now = _utc_timestamp()
        payload["id"] = session_id
        payload["title"] = str(payload.get("title") or "New chat").strip() or "New chat"
        payload.setdefault("created_at", now)
        payload["active_sources"] = list(
            dict.fromkeys(str(source) for source in (payload.get("active_sources") or []))
        )
        payload["turns"] = payload.get("turns") if isinstance(payload.get("turns"), list) else []
        payload["updated_at"] = now
        pre_sig = self._dir_sig()
        cached: list[dict] | None = None
        if self.index_path.exists():
            try:
                raw_idx = json.loads(self.index_path.read_text(encoding="utf-8"))
                raw_items = raw_idx.get("sessions") if isinstance(raw_idx, dict) else None
                if (
                    isinstance(raw_idx, dict)
                    and isinstance(raw_items, list)
                    and raw_idx.get("count") == pre_sig[0]
                    and raw_idx.get("max_mtime_ns") == pre_sig[1]
                    and len(raw_items) == pre_sig[0]
                ):
                    cached = [
                        item
                        for item in raw_items
                        if isinstance(item, dict) and str(item.get("id")) != session_id
                    ]
            except (OSError, json.JSONDecodeError):
                cached = None
        saved_path = _atomic_write_json(self._path(session_id), payload)
        if self.index_path.exists():
            if cached is not None:
                cached.append(self._summary_from_session(payload, session_id))
                self._write_index(cached)
            else:
                self.index_path.unlink(missing_ok=True)
        return saved_path

    def load(self, session_id: str) -> dict:
        path = self._path(session_id)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KeyError(session_id) from None
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read session {session_id}: {exc}") from exc
        if not isinstance(raw, dict):
            raise RuntimeError(f"Session {session_id} is invalid")
        cleaned = strip_png_data(raw)
        if not isinstance(cleaned, dict):
            raise RuntimeError(f"Session {session_id} is invalid")
        cleaned["id"] = validate_safe_id(session_id, "session ID")
        cleaned["title"] = str(cleaned.get("title") or "New chat").strip() or "New chat"
        cleaned["active_sources"] = [
            str(source) for source in (cleaned.get("active_sources") or [])
        ]
        cleaned["turns"] = cleaned.get("turns") if isinstance(cleaned.get("turns"), list) else []
        return cleaned

    def list(self) -> list[dict]:
        if not self.sessions_dir.exists():
            return []
        sessions: list[dict] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                safe_stem = validate_safe_id(path.stem, "session ID")
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            raw["id"] = safe_stem
            raw["title"] = str(raw.get("title") or "New chat").strip() or "New chat"
            sessions.append(raw)
        sessions.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("created_at") or ""),
                str(item.get("id") or ""),
            ),
            reverse=True,
        )
        return sessions

    def rename(self, session_id: str, title: str) -> dict:
        session = self.load(session_id)
        session["title"] = str(title).strip() or "New chat"
        self.save(session)
        return self.load(session_id)

    def list_summaries(self) -> list[dict]:
        """Return lightweight session metadata sorted by updated_at desc via an index cache."""
        if not self.sessions_dir.exists():
            return []
        cached = self._read_index()
        if cached is not None:
            return cached
        summaries: list[dict] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                safe_stem = validate_safe_id(path.stem, "session ID")
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            summaries.append(self._summary_from_session(raw, safe_stem))
        summaries.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("created_at") or ""),
                str(item.get("id") or ""),
            ),
            reverse=True,
        )
        self._write_index(summaries)
        return summaries

    def delete(self, session_id: str) -> bool:
        path = self._path(session_id)
        if not path.exists():
            return False
        pre_sig = self._dir_sig()
        remaining: list[dict] | None = None
        if self.index_path.exists():
            try:
                raw_idx = json.loads(self.index_path.read_text(encoding="utf-8"))
                raw_items = raw_idx.get("sessions") if isinstance(raw_idx, dict) else None
                if (
                    isinstance(raw_idx, dict)
                    and isinstance(raw_items, list)
                    and raw_idx.get("count") == pre_sig[0]
                    and raw_idx.get("max_mtime_ns") == pre_sig[1]
                    and len(raw_items) == pre_sig[0]
                ):
                    remaining = [
                        item
                        for item in raw_items
                        if isinstance(item, dict) and str(item.get("id")) != session_id
                    ]
            except (OSError, json.JSONDecodeError):
                remaining = None
        path.unlink(missing_ok=True)
        if self.index_path.exists():
            if remaining is not None:
                self._write_index(remaining)
            else:
                self.index_path.unlink(missing_ok=True)
        return True


class CollectionStore:
    """Store named PDF collections atomically in data/collections.json."""

    def __init__(self, data_dir: Path | str = "data") -> None:
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "collections.json"

    def load(self) -> dict[str, list[str]]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        result: dict[str, list[str]] = {}
        for name, sources in raw.items():
            try:
                safe_name = validate_collection_name(str(name))
            except ValueError:
                continue
            if isinstance(sources, list):
                result[safe_name] = list(dict.fromkeys(str(source) for source in sources))
        return result

    def save(self, collections: dict[str, list[str]]) -> Path:
        cleaned: dict[str, list[str]] = {}
        for name, sources in sorted(collections.items()):
            safe_name = validate_collection_name(str(name))
            cleaned[safe_name] = list(dict.fromkeys(str(source) for source in sources))
        return _atomic_write_json(self.path, cleaned)

    def create(self, name: str, sources: list[str] | None = None) -> dict[str, list[str]]:
        safe_name = validate_collection_name(name)
        collections = self.load()
        if sources is None:
            collections.setdefault(safe_name, [])
        else:
            collections[safe_name] = list(dict.fromkeys(str(source) for source in sources))
        self.save(collections)
        return collections

    def delete(self, name: str) -> dict[str, list[str]]:
        safe_name = validate_collection_name(name)
        collections = self.load()
        if safe_name in collections:
            collections.pop(safe_name, None)
            self.save(collections)
        return collections

    def set_sources(self, name: str, sources: list[str]) -> dict[str, list[str]]:
        safe_name = validate_collection_name(name)
        collections = self.load()
        collections[safe_name] = list(dict.fromkeys(str(source) for source in sources))
        self.save(collections)
        return collections

    def assign(self, name: str, source: str) -> dict[str, list[str]]:
        safe_name = validate_collection_name(name)
        collections = self.load()
        sources = collections.setdefault(safe_name, [])
        if source not in sources:
            sources.append(source)
        self.save(collections)
        return collections

    def remove_pdf(self, source: str) -> dict[str, list[str]]:
        collections = self.load()
        changed = False
        for name, sources in list(collections.items()):
            kept = [item for item in sources if item != source]
            if kept != sources:
                collections[name] = kept
                changed = True
        if changed:
            self.save(collections)
        return collections

    def prune_missing_sources(self, valid_sources: Iterable[str]) -> dict[str, list[str]]:
        """Drop references to PDFs that are no longer indexed in the library."""
        valid_set = {str(src) for src in valid_sources}
        collections = self.load()
        changed = False
        for name, sources in list(collections.items()):
            kept = [item for item in sources if item in valid_set]
            if kept != sources:
                collections[name] = kept
                changed = True
        if changed:
            self.save(collections)
        return collections


def create_session(data_dir: Path | str = "data", title: str = "New chat") -> dict:
    return SessionStore(data_dir).create(title)


def list_sessions(data_dir: Path | str = "data") -> list[dict]:
    return SessionStore(data_dir).list()


def load_session(session_id: str, data_dir: Path | str = "data") -> dict:
    return SessionStore(data_dir).load(session_id)


def save_session(session: dict, data_dir: Path | str = "data") -> Path:
    return SessionStore(data_dir).save(session)


def rename_session(session_id: str, title: str, data_dir: Path | str = "data") -> dict:
    return SessionStore(data_dir).rename(session_id, title)


def delete_session(session_id: str, data_dir: Path | str = "data") -> bool:
    return SessionStore(data_dir).delete(session_id)


def load_collections(data_dir: Path | str = "data") -> dict[str, list[str]]:
    return CollectionStore(data_dir).load()


def save_collections(
    collections: dict[str, list[str]],
    data_dir: Path | str = "data",
) -> Path:
    return CollectionStore(data_dir).save(collections)


def remove_pdf_from_collections(source: str, data_dir: Path | str = "data") -> dict[str, list[str]]:
    return CollectionStore(data_dir).remove_pdf(source)


def _plain_sanitize_markdown(text: str) -> str:
    """Neutralize Markdown links/images while preserving raw angle brackets for html.escape."""
    cleaned = _MD_IMAGE_PATTERN.sub(lambda m: f"[image: {m.group(1) or 'omitted'}]", text)
    cleaned = _MD_IMAGE_REFERENCE_PATTERN.sub(
        lambda m: f"[image: {m.group(1) or 'omitted'}]", cleaned
    )
    cleaned = _MD_LINK_REFERENCE_PATTERN.sub("", cleaned)
    cleaned = _MD_LINK_SCHEME_PATTERN.sub(lambda m: m.group(1), cleaned)
    return _ANGLE_AUTOLINK_PATTERN.sub("[link omitted]", cleaned)


def build_markdown_export(
    session: dict,
    active_sources: list[str] | None = None,
    sanitize: Callable[[str], str] | None = None,
) -> str:
    """Build a self-contained, sanitized Markdown export for a chat session."""
    sanitize_fn = sanitize or sanitize_markdown_output

    def _plain(value: object) -> str:
        text = _plain_sanitize_markdown(str(value)).replace("\r", " ").replace("\n", " ").strip()
        return html.escape(text.replace("`", "'"))

    title = _plain(session.get("title") or "New chat")
    sources = active_sources if active_sources is not None else session.get("active_sources") or []
    lines = [f"# {title}", "", "## Active sources"]
    if sources:
        lines.extend(f"- {_plain(source)}" for source in sources)
    else:
        lines.append("- None")

    lines.extend(["", "## Conversation"])
    for turn in session.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        question = _plain(turn.get("question") or "")
        raw_answer = sanitize_fn(str(turn.get("answer") or "")).strip()
        answer = _DETAILS_TAG_PATTERN.sub(lambda m: html.escape(m.group(0)), raw_answer)
        lines.extend(["", f"### Q: {question}", "", answer or "_No answer._"])

        verified = [
            str(citation).strip()
            for citation in (turn.get("citations") or [])
            if str(citation).strip()
        ]
        if verified:
            lines.extend(["", "**Verified citations:**"])
            lines.extend(f"- `{_plain(citation)}`" for citation in verified)

        excerpts = turn.get("sources") or []
        if excerpts:
            lines.extend(["", "<details>", "<summary>Source excerpts</summary>", ""])
            for excerpt in excerpts:
                if not isinstance(excerpt, dict):
                    continue
                source = _plain(excerpt.get("source") or "Unknown")
                page = _plain(excerpt.get("page") or "?")
                text = sanitize_fn(str(excerpt.get("text") or "")).strip()
                text = html.escape(text)
                lines.extend([f"**{source}, p. {page}**", "", text, ""])
            lines.append("</details>")
    return "\n".join(lines).rstrip() + "\n"
