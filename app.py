"""Minimal, student-friendly Streamlit web UI for local-pdf-rag."""

from __future__ import annotations

import re
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from local_pdf_rag.config import (
    DEFAULT_ACTIVE_PROFILE_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OLLAMA_URL,
    HardwareProfile,
    load_active_profile,
    load_profiles,
    save_active_profile,
)
from local_pdf_rag.grounding import build_html_evidence_report
from local_pdf_rag.ingest import parse_page_range
from local_pdf_rag.llm import (
    ModelInfo,
    OllamaClient,
    OllamaError,
    OllamaStatus,
    expand_followup_query,
    is_visual_limitation_response,
)
from local_pdf_rag.retriever import CrossEncoderReranker, HybridRetriever, RetrievalMode
from local_pdf_rag.sessions import (
    CollectionStore,
    SessionStore,
    auto_title,
    build_markdown_export,
    sanitize_markdown_output,
)
from local_pdf_rag.store import (
    EmbeddingModelMismatchError,
    FastEmbedEmbedder,
    VectorStore,
)
from local_pdf_rag.vision import (
    HighlightedPage,
    PageImage,
    VisionMode,
    collect_page_images,
    render_highlighted_page,
    should_use_vision,
)

TIER_ORDER = ("minimum", "recommended", "best")


@st.cache_resource(show_spinner=False)
def _get_embedder() -> FastEmbedEmbedder:
    """Share a single embedding model instance across browser tabs."""
    return FastEmbedEmbedder()


def _get_store() -> VectorStore:
    if "vector_store" not in st.session_state:
        st.session_state["vector_store"] = VectorStore(
            data_dir=DEFAULT_DATA_DIR,
            embedder=_get_embedder(),
        )
    store = st.session_state["vector_store"]
    store.reload()
    return store


@st.cache_resource(show_spinner=False)
def _get_reranker() -> CrossEncoderReranker:
    """Share a single CPU cross-encoder reranker instance across browser tabs."""
    return CrossEncoderReranker()


def _get_retriever(store: VectorStore) -> HybridRetriever:
    if "retriever" not in st.session_state:
        st.session_state["retriever"] = HybridRetriever(store, reranker=_get_reranker())
    return st.session_state["retriever"]


@st.cache_data(ttl=10, show_spinner=False)
def _cached_ollama_status(base_url: str) -> OllamaStatus:
    return OllamaClient(base_url=base_url).check_status()


@st.cache_data(ttl=10, show_spinner=False)
def _cached_model_info(
    base_url: str,
    model: str,
    fallback_vision: bool | None,
    fallback_num_ctx: int | None,
) -> ModelInfo:
    return OllamaClient(base_url=base_url).get_model_info(
        model,
        fallback_vision=fallback_vision,
        fallback_context_length=fallback_num_ctx,
    )


def _ordered_profile_keys(profiles: dict) -> list[str]:
    keys = [k for k in TIER_ORDER if k in profiles]
    for k in profiles:
        if k not in keys:
            keys.append(k)
    return keys


_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_sanitize_markdown_output = sanitize_markdown_output


def _build_markdown_export(session: dict, active_sources: list[str] | None = None) -> str:
    """Build a Markdown export using the app's offline Markdown sanitizer."""
    return build_markdown_export(session, active_sources, sanitize=_sanitize_markdown_output)


def _export_cache_key(
    title: str,
    active_sources: list[str],
    turns: list[dict],
) -> tuple:
    """Build a deterministic signature for export caching across Streamlit reruns."""
    turn_keys = tuple(
        (
            str(turn.get("question") or ""),
            str(turn.get("answer") or ""),
            tuple(str(c) for c in (turn.get("citations") or ())),
            tuple(
                (
                    str(src.get("source") or ""),
                    src.get("page"),
                    str(src.get("text") or ""),
                )
                for src in (turn.get("sources") or ())
                if isinstance(src, dict)
            ),
        )
        for turn in turns
        if isinstance(turn, dict)
    )
    return (title, tuple(active_sources), turn_keys)


def _get_cached_exports(
    export_session: dict,
    export_title: str,
    export_sources: list[str],
) -> tuple[str, str]:
    """Return cached (markdown, html_report) unless title, sources, or turns changed."""
    turns = list(export_session.get("turns") or [])
    cache_key = _export_cache_key(export_title, export_sources, turns)
    cached = st.session_state.get("_export_cache")
    if isinstance(cached, tuple) and len(cached) == 3 and cached[0] == cache_key:
        return cached[1], cached[2]
    markdown = _build_markdown_export(export_session, export_sources)
    html_report = build_html_evidence_report(export_session, export_sources)
    st.session_state["_export_cache"] = (cache_key, markdown, html_report)
    return markdown, html_report


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_render_highlighted_page(
    pdf_path_str: str,
    file_sig: tuple[int, int] | None,
    page_num: int,
    highlight_text: str | None,
    source: str,
) -> HighlightedPage:
    """Cache rendered citation preview PNGs keyed by file mtime/size, page, and highlight."""
    del file_sig
    return render_highlighted_page(
        Path(pdf_path_str),
        page_num,
        highlight_text=highlight_text,
        source=source,
    )


def _save_uploaded_pdf(uploaded_file, target_dir: Path) -> Path:
    raw_name = str(uploaded_file.name or "")
    safe_name = re.split(r"[/\\]", raw_name)[-1].strip()
    safe_name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", safe_name).rstrip(". ")
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid uploaded filename: {raw_name!r}")
    stem = Path(safe_name).stem.upper()
    if stem in _WINDOWS_RESERVED_STEMS:
        safe_name = f"_{safe_name}"
    base_dir = target_dir.resolve()
    dest = (base_dir / safe_name).resolve()
    if dest.parent != base_dir:
        raise ValueError(f"Unsafe upload path rejected: {raw_name!r}")
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def _set_flash(kind: str, message: str) -> None:
    st.session_state.setdefault("flash_messages", []).append((kind, message))


def _render_flash_messages() -> None:
    messages = st.session_state.pop("flash_messages", [])
    for kind, message in messages:
        if kind == "success":
            st.success(message)
        elif kind == "warning":
            st.warning(message)
        elif kind == "error":
            st.error(message)
        else:
            st.info(message)


def _is_preview_active(turn_id: int, src_idx: int) -> bool:
    active = st.session_state.get("active_page_preview")
    return (
        isinstance(active, dict)
        and active.get("turn_id") == turn_id
        and active.get("src_idx") == src_idx
    )


def _render_page_preview(
    store: VectorStore,
    source: str,
    cited_page: int,
    highlight_text: str,
    turn_id: int,
    src_idx: int,
) -> None:
    """Render an on-demand highlighted PDF page preview with bounded page navigation."""
    active = st.session_state.get("active_page_preview")
    current_page = (
        int(active.get("current_page", cited_page))
        if isinstance(active, dict)
        else cited_page
    )
    if current_page < 1:
        current_page = 1

    pdf_path = store.get_pdf_path(source)
    if pdf_path is None:
        st.info(f"Local PDF copy for `{source}` is not available for preview.")
        if st.button("Close preview", key=f"preview_close::{turn_id}::{src_idx}"):
            st.session_state.pop("active_page_preview", None)
            st.rerun()
        return

    try:
        stat = pdf_path.stat()
        file_sig: tuple[int, int] | None = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        file_sig = None

    try:
        rendered = _cached_render_highlighted_page(
            str(pdf_path),
            file_sig,
            current_page,
            highlight_text if current_page == cited_page else None,
            source,
        )
    except IndexError:
        try:
            rendered = _cached_render_highlighted_page(
                str(pdf_path),
                file_sig,
                1,
                highlight_text if cited_page == 1 else None,
                source,
            )
            if isinstance(active, dict):
                st.session_state["active_page_preview"] = {**active, "current_page": 1}
        except (OSError, ValueError, IndexError, RuntimeError) as exc:
            st.warning(f"Could not render page preview: {exc}")
            if st.button("Close preview", key=f"preview_close::{turn_id}::{src_idx}"):
                st.session_state.pop("active_page_preview", None)
                st.rerun()
            return
    except (OSError, ValueError, RuntimeError) as exc:
        st.warning(f"Could not render page preview: {exc}")
        if st.button("Close preview", key=f"preview_close::{turn_id}::{src_idx}"):
            st.session_state.pop("active_page_preview", None)
            st.rerun()
        return

    col_prev, col_info, col_next, col_close = st.columns([1.3, 2.2, 1.3, 1.0])
    with col_prev:
        prev_label = f"Prev (p. {rendered.page - 1})" if rendered.page > 1 else "Prev"
        if st.button(
            prev_label,
            key=f"preview_prev::{turn_id}::{src_idx}",
            disabled=rendered.page <= 1,
            use_container_width=True,
        ):
            if isinstance(active, dict):
                st.session_state["active_page_preview"] = {
                    **active,
                    "current_page": max(1, rendered.page - 1),
                }
            st.rerun()
    with col_info:
        if rendered.page == cited_page:
            st.markdown(f"**Page {rendered.page} of {rendered.total_pages}**")
        else:
            st.markdown(
                f"**Page {rendered.page} of {rendered.total_pages}** *(cited: p. {cited_page})*"
            )
    with col_next:
        next_label = (
            f"Next (p. {rendered.page + 1})"
            if rendered.page < rendered.total_pages
            else "Next"
        )
        if st.button(
            next_label,
            key=f"preview_next::{turn_id}::{src_idx}",
            disabled=rendered.page >= rendered.total_pages,
            use_container_width=True,
        ):
            if isinstance(active, dict):
                st.session_state["active_page_preview"] = {
                    **active,
                    "current_page": min(rendered.total_pages, rendered.page + 1),
                }
            st.rerun()
    with col_close:
        if st.button(
            "Close",
            key=f"preview_close::{turn_id}::{src_idx}",
            use_container_width=True,
        ):
            st.session_state.pop("active_page_preview", None)
            st.rerun()

    st.image(rendered.png_bytes, width=600)
    if rendered.page == cited_page:
        if rendered.match_count > 0:
            st.caption(
                f"Highlighted {rendered.match_count} matched passage(s) on p. {rendered.page}."
            )
        else:
            st.caption(
                f"Showing p. {rendered.page} (no selectable text match to highlight)."
            )
    else:
        st.caption(
            f"Viewing adjacent page p. {rendered.page} of {rendered.total_pages} "
            f"(cited: p. {cited_page})."
        )


def _render_assistant_message(
    entry: dict,
    store: VectorStore | None = None,
    turn_id: int = 0,
) -> None:
    if entry.get("found", True):
        st.markdown(_sanitize_markdown_output(entry["answer"]))
        citations = entry.get("citations") or []
        if citations:
            st.caption("Pages cited: " + " · ".join(f"`{c}`" for c in citations))
        elif entry.get("used_vision") or not is_visual_limitation_response(entry["answer"]):
            st.warning("No verified page citations detected in this answer.")
        inspected = entry.get("inspected_pages") or []
        if entry.get("used_vision") and inspected:
            st.caption("Inspected visually: " + " · ".join(f"`{p}`" for p in inspected))
        unverified = entry.get("unverified_citations") or []
        if unverified:
            st.warning(
                "Double-check these page references: "
                + " · ".join(f"`{c}`" for c in unverified)
            )
    else:
        st.info(entry["answer"])

    reasoning = str(entry.get("reasoning") or "").strip()
    if reasoning:
        with st.expander("Reasoning", expanded=False):
            st.markdown(_sanitize_markdown_output(reasoning))

    sources = entry.get("sources") or []
    if sources:
        active = st.session_state.get("active_page_preview")
        has_active_preview = isinstance(active, dict) and active.get("turn_id") == turn_id
        shown_thumbs: set[tuple[str, int]] = set()
        with st.expander("View sources", expanded=has_active_preview):
            for idx, src in enumerate(sources, start=1):
                source_name = str(src["source"])
                cited_page = int(src["page"])
                preview_open = store is not None and _is_preview_active(turn_id, idx)
                col_title, col_action = st.columns([4, 1.5])
                with col_title:
                    st.markdown(f"**{source_name}, p. {cited_page}**")
                with col_action:
                    if store is not None and not preview_open:
                        if st.button(
                            "Inspect page",
                            key=f"preview_open::{turn_id}::{idx}",
                            use_container_width=True,
                        ):
                            st.session_state["active_page_preview"] = {
                                "turn_id": turn_id,
                                "src_idx": idx,
                                "source": source_name,
                                "cited_page": cited_page,
                                "current_page": cited_page,
                            }
                            st.rerun()
                key = (source_name, cited_page)
                thumb = src.get("thumb")
                if not preview_open and thumb is not None and key not in shown_thumbs:
                    st.image(thumb, width=420)
                    shown_thumbs.add(key)
                if preview_open and store is not None:
                    _render_page_preview(
                        store=store,
                        source=source_name,
                        cited_page=cited_page,
                        highlight_text=str(src.get("text", "")),
                        turn_id=turn_id,
                        src_idx=idx,
                    )
                st.caption(src["text"])
                if idx < len(sources):
                    st.divider()


def _expand_followup_query(question: str, chat_history: list[dict]) -> str:
    """Append the previous question during retrieval for short/anaphoric follow-ups."""
    prior_questions = [str(turn.get("question", "")) for turn in chat_history]
    return expand_followup_query(question, prior_questions)


def main() -> None:
    st.set_page_config(page_title="local-pdf-rag", layout="centered")

    try:
        store = _get_store()
    except EmbeddingModelMismatchError as exc:
        st.title("local-pdf-rag")
        st.error(str(exc))
        st.info(
            "Your indexed PDFs were built with an older embedding model (`v1.x`). "
            "Remove the `data\\` folder (or run `uninstall.ps1` option 1) and re-add your PDFs."
        )
        return
    retriever = _get_retriever(store)
    profiles = load_profiles()
    active_profile = load_active_profile(DEFAULT_ACTIVE_PROFILE_PATH)
    if active_profile.id not in profiles:
        profiles[active_profile.id] = active_profile
    client = OllamaClient(base_url=DEFAULT_OLLAMA_URL)
    status = _cached_ollama_status(DEFAULT_OLLAMA_URL)
    entries = store.list_pdfs()

    session_store = SessionStore(store.data_dir)
    collection_store = CollectionStore(store.data_dir)
    indexed_source_names = [str(item["source"]) for item in entries]
    if collection_store.path.exists():
        collections = collection_store.prune_missing_sources(indexed_source_names)
    else:
        collections = {}

    # Apply any deferred widget resets before instantiating sidebar widgets.
    pending_session_id = st.session_state.pop("_pending_session_id", None)
    if pending_session_id is not None:
        st.session_state["active_session_id"] = pending_session_id or None
        st.session_state.pop("session_switch", None)
    pending_collection_filter = st.session_state.pop("_pending_collection_filter", None)
    if pending_collection_filter is not None:
        st.session_state["collection_filter"] = pending_collection_filter

    existing_sessions = session_store.list_summaries()
    active_session: dict | None = None

    if "active_session_id" not in st.session_state:
        # Restore the latest saved session on fresh startup, without overwriting
        # any pre-seeded in-memory chat_history (e.g. AppTest fixtures).
        if existing_sessions and "chat_history" not in st.session_state:
            latest_id = str(existing_sessions[0]["id"])
            try:
                active_session = session_store.load(latest_id)
                st.session_state["active_session_id"] = latest_id
                st.session_state["chat_history"] = list(active_session.get("turns") or [])
            except (KeyError, RuntimeError, ValueError):
                st.session_state["active_session_id"] = None
        else:
            st.session_state["active_session_id"] = None

    active_session_id: str | None = st.session_state.get("active_session_id")
    if active_session is None and active_session_id:
        try:
            active_session = session_store.load(active_session_id)
        except (KeyError, RuntimeError, ValueError):
            active_session = None
            active_session_id = None
            st.session_state["active_session_id"] = None

    def _persist_active_session(active_sources: list[str] | None = None) -> dict:
        nonlocal active_session, active_session_id
        history = st.session_state.setdefault("chat_history", [])
        if active_session is None:
            initial_title = (
                auto_title(str(history[0].get("question") or "New chat"))
                if history
                else "New chat"
            )
            active_session = session_store.create(title=initial_title)
            active_session_id = str(active_session["id"])
            st.session_state["active_session_id"] = active_session_id
        payload = dict(active_session)
        payload["turns"] = history
        if active_sources is not None:
            payload["active_sources"] = list(active_sources)
        if history and str(payload.get("title") or "New chat") == "New chat":
            payload["title"] = auto_title(str(history[0].get("question") or "New chat"))
        session_store.save(payload)
        active_session = session_store.load(str(payload["id"]))
        active_session_id = str(active_session["id"])
        return active_session

    if "top_k_slider" not in st.session_state:
        st.session_state["top_k_slider"] = min(max(active_profile.top_k, 1), 8)

    with st.sidebar:
        # 1. Collections & Library (retrieval scope first so active_sources is always current)
        st.subheader("Collections")
        collection_options = ["All PDFs", *sorted(collections)]
        if st.session_state.get("collection_filter") not in collection_options:
            st.session_state["collection_filter"] = "All PDFs"
        collection_filter = st.selectbox(
            "Retrieval scope",
            options=collection_options,
            key="collection_filter",
        )
        with st.expander("Manage collections", expanded=False):
            new_collection = st.text_input(
                "New collection name",
                key="new_collection_name",
                placeholder="Physics",
            )
            if st.button("Create collection", use_container_width=True, key="create_collection"):
                name = new_collection.strip()
                if name:
                    try:
                        collection_store.create(name)
                        _set_flash("success", f"Created collection `{name}`.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

            if collections:
                collection_name = st.selectbox(
                    "Collection",
                    options=sorted(collections),
                    key="manage_collection_name",
                )
                assigned = st.multiselect(
                    "PDFs in this collection",
                    options=indexed_source_names,
                    default=[
                        source
                        for source in collections.get(collection_name, [])
                        if source in indexed_source_names
                    ],
                    key=f"collection_sources::{collection_name}",
                )
                if st.button(
                    "Save collection",
                    use_container_width=True,
                    key=f"save_collection::{collection_name}",
                ):
                    collection_store.set_sources(collection_name, assigned)
                    _set_flash("success", f"Saved collection `{collection_name}`.")
                    st.rerun()
                if st.button(
                    "Delete collection",
                    use_container_width=True,
                    key=f"delete_collection::{collection_name}",
                ):
                    collection_store.delete(collection_name)
                    st.session_state["_pending_collection_filter"] = "All PDFs"
                    _set_flash("info", f"Deleted collection `{collection_name}`.")
                    st.rerun()

        st.divider()
        st.subheader("Your PDFs")
        selected_sources: list[str] = []
        if collection_filter != "All PDFs":
            collection_source_set = set(collections.get(collection_filter, []))
            visible_entries = [
                entry for entry in entries if str(entry["source"]) in collection_source_set
            ]
        else:
            visible_entries = entries

        if not entries:
            st.caption("No files added yet.")
        elif not visible_entries:
            st.caption(f"No PDFs assigned to `{collection_filter}` yet.")
        else:
            if len(visible_entries) >= 2:
                btn_all, btn_none = st.columns(2)
                with btn_all:
                    if st.button("All", use_container_width=True, key="select_all_pdfs"):
                        for item in visible_entries:
                            st.session_state[f"filter::{item['source']}"] = True
                        st.rerun()
                with btn_none:
                    if st.button("None", use_container_width=True, key="select_none_pdfs"):
                        for item in visible_entries:
                            st.session_state[f"filter::{item['source']}"] = False
                        st.rerun()
            for entry in visible_entries:
                source = str(entry["source"])
                col_check, col_del = st.columns([5, 1])
                with col_check:
                    checked = st.checkbox(
                        source,
                        value=True,
                        key=f"filter::{source}",
                        help=f"{entry['pages']} page(s)",
                    )
                    if checked:
                        selected_sources.append(source)
                with col_del:
                    if st.button("×", key=f"del::{source}", help=f"Remove {source}"):
                        if store.delete_pdf(source):
                            active_preview = st.session_state.get("active_page_preview")
                            if (
                                isinstance(active_preview, dict)
                                and active_preview.get("source") == source
                            ):
                                st.session_state.pop("active_page_preview", None)
                            _set_flash("info", f"Removed `{source}`.")
                            st.rerun()

        st.divider()

        # 2. Persistent Chat Sessions & Markdown Export
        st.subheader("Chat sessions")
        session_labels = {
            str(item["id"]): str(item.get("title") or "New chat")
            for item in existing_sessions
        }
        session_ids = list(session_labels)
        if session_ids:
            if active_session_id not in session_ids:
                select_options = ["__new__", *session_ids]
                session_labels["__new__"] = "Unsaved new chat"
                current_choice = "__new__"
            else:
                select_options = session_ids
                current_choice = active_session_id
            if st.session_state.get("session_switch") not in select_options:
                st.session_state["session_switch"] = current_choice
            selected_session = st.selectbox(
                "Saved session",
                options=select_options,
                format_func=lambda sid: session_labels.get(sid, "New chat"),
                key="session_switch",
            )
            if selected_session != current_choice and selected_session != "__new__":
                try:
                    loaded = session_store.load(selected_session)
                except (KeyError, RuntimeError, ValueError):
                    loaded = None
                if loaded is not None:
                    st.session_state["_pending_session_id"] = str(loaded["id"])
                    st.session_state["chat_history"] = list(loaded.get("turns") or [])
                    st.session_state.pop("active_page_preview", None)
                    st.session_state["show_session_rename"] = False
                    st.rerun()
        else:
            st.caption("No saved sessions yet.")

        new_col, rename_col, delete_col = st.columns(3)
        with new_col:
            if st.button("New", use_container_width=True, key="session_new"):
                created = session_store.create()
                st.session_state["_pending_session_id"] = str(created["id"])
                st.session_state["chat_history"] = []
                st.session_state.pop("active_page_preview", None)
                st.session_state["show_session_rename"] = False
                st.rerun()
        with rename_col:
            if st.button(
                "Rename",
                use_container_width=True,
                key="session_rename",
                disabled=active_session_id is None,
            ):
                st.session_state["show_session_rename"] = not st.session_state.get(
                    "show_session_rename", False
                )
        with delete_col:
            if st.button(
                "Delete",
                use_container_width=True,
                key="session_delete",
                disabled=active_session_id is None,
            ):
                if active_session_id is not None:
                    session_store.delete(active_session_id)
                remaining = session_store.list_summaries()
                if remaining:
                    next_id = str(remaining[0]["id"])
                    try:
                        next_session = session_store.load(next_id)
                        st.session_state["_pending_session_id"] = next_id
                        st.session_state["chat_history"] = list(next_session.get("turns") or [])
                    except (KeyError, RuntimeError, ValueError):
                        st.session_state["_pending_session_id"] = ""
                        st.session_state["chat_history"] = []
                else:
                    st.session_state["_pending_session_id"] = ""
                    st.session_state["chat_history"] = []
                st.session_state.pop("active_page_preview", None)
                st.session_state["show_session_rename"] = False
                st.rerun()

        if st.session_state.get("show_session_rename", False) and active_session_id is not None:
            rename_title = st.text_input(
                "Session title",
                value=str((active_session or {}).get("title") or "New chat"),
                key="session_rename_title",
            )
            save_col, cancel_col = st.columns(2)
            with save_col:
                if st.button("Save title", use_container_width=True, key="session_rename_save"):
                    session_store.rename(active_session_id, rename_title)
                    st.session_state["show_session_rename"] = False
                    st.rerun()
            with cancel_col:
                if st.button("Cancel", use_container_width=True, key="session_rename_cancel"):
                    st.session_state["show_session_rename"] = False
                    st.rerun()

        if st.session_state.get("chat_history"):
            export_title = str((active_session or {}).get("title") or "New chat")
            export_sources = selected_sources or list(
                (active_session or {}).get("active_sources") or []
            )
            export_session = {
                **(active_session or {}),
                "title": export_title,
                "turns": st.session_state["chat_history"],
                "active_sources": export_sources,
            }
            markdown, html_report = _get_cached_exports(
                export_session,
                export_title,
                export_sources,
            )
            export_name = re.sub(r"[^A-Za-z0-9._-]+", "-", export_title).strip("-") or "chat"
            exp_md_col, exp_html_col = st.columns(2)
            with exp_md_col:
                st.download_button(
                    "Export (.md)",
                    data=markdown,
                    file_name=f"{export_name}.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="export_chat_markdown",
                )
            with exp_html_col:
                st.download_button(
                    "Export (.html)",
                    data=html_report,
                    file_name=f"{export_name}.html",
                    mime="text/html",
                    use_container_width=True,
                    key="export_chat_html",
                )
        else:
            st.session_state.pop("_export_cache", None)

        st.divider()

        # 2. Add PDFs
        st.subheader("Add PDFs")
        uploaded_files = st.file_uploader(
            "Upload PDF notes or textbooks",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        page_range_text = st.text_input(
            "Pages (optional)",
            placeholder="All pages, or e.g. 1-15",
            help="For large scanned books, add just one chapter at a time (pages merge safely).",
        )
        index_clicked = bool(
            uploaded_files
            and st.button("Add to library", type="primary", use_container_width=True)
        )

        st.divider()

        # 3. Technical settings tucked away cleanly
        with st.expander("Settings", expanded=False):
            keys = _ordered_profile_keys(profiles)
            default_index = keys.index(active_profile.id) if active_profile.id in keys else 0
            selected_key = st.selectbox(
                "Performance preset",
                options=keys,
                index=default_index,
                format_func=lambda k: profiles[k].label,
            )
            selected_profile = profiles[selected_key]
            if selected_profile.id != active_profile.id:
                save_active_profile(selected_profile, DEFAULT_ACTIVE_PROFILE_PATH)
                st.session_state["top_k_slider"] = min(max(selected_profile.top_k, 1), 8)
                st.rerun()

            base_preset = profiles[selected_key]
            model_options = ["__preset__"]
            if status.running:
                for installed in status.models:
                    if installed not in model_options:
                        model_options.append(installed)
            if active_profile.custom_model and active_profile.custom_model not in model_options:
                model_options.append(active_profile.custom_model)

            current_model_choice = (
                active_profile.custom_model if active_profile.custom_model else "__preset__"
            )
            model_default = (
                model_options.index(current_model_choice)
                if current_model_choice in model_options
                else 0
            )
            selected_model_choice = st.selectbox(
                "Ollama model",
                options=model_options,
                index=model_default,
                format_func=lambda opt: (
                    f"Preset default ({base_preset.model})" if opt == "__preset__" else opt
                ),
                help="Keep the preset default or pick any locally installed Ollama model.",
            )
            if selected_model_choice != current_model_choice:
                if selected_model_choice == "__preset__":
                    save_active_profile(base_preset, DEFAULT_ACTIVE_PROFILE_PATH)
                else:
                    is_preset_model = selected_model_choice.lower() == base_preset.model.lower()
                    fallback_vision = base_preset.vision if is_preset_model else None
                    fallback_ctx = base_preset.num_ctx if is_preset_model else None
                    picked_info = (
                        _cached_model_info(
                            DEFAULT_OLLAMA_URL,
                            selected_model_choice,
                            fallback_vision,
                            fallback_ctx,
                        )
                        if status.running
                        else ModelInfo(
                            model=selected_model_choice,
                            vision=bool(fallback_vision) if fallback_vision is not None else False,
                            thinking=False,
                            context_length=base_preset.num_ctx,
                        )
                    )
                    capped_ctx = (
                        min(base_preset.num_ctx, picked_info.context_length)
                        if picked_info.context_length
                        else base_preset.num_ctx
                    )
                    updated_profile = HardwareProfile(
                        id=base_preset.id,
                        label=base_preset.label,
                        target_hardware=base_preset.target_hardware,
                        model=selected_model_choice,
                        approx_memory=base_preset.approx_memory,
                        num_ctx=capped_ctx,
                        top_k=base_preset.top_k,
                        vision=picked_info.vision,
                        custom_model=selected_model_choice,
                    )
                    save_active_profile(updated_profile, DEFAULT_ACTIVE_PROFILE_PATH)
                st.rerun()

            model_info = ModelInfo(
                model=active_profile.model,
                vision=active_profile.vision,
                thinking=False,
                context_length=active_profile.num_ctx,
            )
            if status.running and client.has_model(active_profile.model, status=status):
                is_preset_model = (
                    active_profile.custom_model is None
                    or active_profile.model.lower() == base_preset.model.lower()
                )
                model_info = _cached_model_info(
                    DEFAULT_OLLAMA_URL,
                    active_profile.model,
                    active_profile.vision if is_preset_model else None,
                    active_profile.num_ctx if is_preset_model else None,
                )
                effective_ctx = (
                    min(active_profile.num_ctx, model_info.context_length)
                    if model_info.context_length
                    else active_profile.num_ctx
                )
                active_profile = replace(
                    active_profile,
                    vision=model_info.vision,
                    num_ctx=effective_ctx,
                )

            if status.running and client.has_model(active_profile.model, status=status):
                st.caption(f"Ready: `{active_profile.model}`")
            elif not status.running:
                st.caption("Local AI (Ollama) is not running.")
            else:
                st.caption(f"Missing model: `{active_profile.model}`")

            if st.button("Refresh status", use_container_width=True):
                _cached_ollama_status.clear()
                _cached_model_info.clear()
                st.rerun()

            enable_ocr = st.checkbox(
                "Read scanned pages (OCR)",
                value=True,
                help="Automatically runs when a page has very little selectable text.",
            )
            top_k = st.slider(
                "Sources per answer",
                min_value=1,
                max_value=8,
                key="top_k_slider",
            )
            mode_label = st.radio(
                "Search style",
                options=["Balanced (recommended)", "Meaning only"],
                index=0,
            )
            retrieval_mode: RetrievalMode = (
                "hybrid" if mode_label.startswith("Balanced") else "semantic"
            )
            use_reranker = st.checkbox(
                "Smart reranking",
                value=True,
                help="Uses a local CPU cross-encoder to reorder top matches before answering.",
            )
            vision_label = st.selectbox(
                "Vision page reading",
                options=["Auto (recommended)", "Always", "Off"],
                index=0,
                disabled=not active_profile.vision,
                help=(
                    "Sends up to 2 retrieved PDF page images to the local Vision model "
                    "for graphs, diagrams, tables, and scanned pages."
                ),
            )
            vision_mode: VisionMode = (
                "always"
                if vision_label == "Always"
                else "off"
                if vision_label == "Off"
                else "auto"
            )
            reasoning_enabled = st.checkbox(
                "Show reasoning",
                value=False,
                disabled=not model_info.thinking,
                help=(
                    "For thinking-capable models (such as qwen3 or deepseek-r1), "
                    "defaults to fast direct answers; turn on to display reasoning in a "
                    "collapsed expander."
                ),
            )

        if st.session_state.get("chat_history"):
            st.divider()
            if st.button("Clear chat", use_container_width=True):
                st.session_state["chat_history"] = []
                st.session_state.pop("active_page_preview", None)
                if active_session_id is not None:
                    _persist_active_session(selected_sources)
                st.rerun()

    # Minimal main view
    st.title("local-pdf-rag")
    if active_profile.vision:
        st.caption(
            "Ask questions about your PDFs and get answers with page numbers. "
            "Vision enabled for graphs, diagrams, and tables."
        )
    else:
        st.caption(
            "Ask questions about your PDFs and get answers with page numbers. "
            "Text-only preset: switch to Recommended/Best in Settings for Vision."
        )

    if not status.running:
        st.warning("Ollama is not running. Start Ollama to ask questions.")
    elif not client.has_model(active_profile.model, status=status):
        st.warning(
            f"Model `{active_profile.model}` is not installed yet. "
            f"Run `ollama pull {active_profile.model}` in your terminal."
        )

    _render_flash_messages()

    # Live indexing progress bar in main area (never hides ask_form on invalid page range).
    if index_clicked and uploaded_files:
        parsed_range = None
        range_valid = True
        try:
            parsed_range = parse_page_range(page_range_text)
        except ValueError as exc:
            st.error(str(exc))
            range_valid = False

        if range_valid:
            with st.status("Adding your PDFs...", expanded=True) as index_status:
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                with tempfile.TemporaryDirectory() as tmp_dir, store.batch():
                    tmp_path = Path(tmp_dir)
                    added_files = 0
                    for idx, uploaded in enumerate(uploaded_files):
                        file_label = str(uploaded.name)
                        status_text.write(f"Reading `{file_label}`...")
                        progress_bar.progress(0.05)

                        def _on_ocr_progress(
                            done: int,
                            total: int,
                            page_num: int,
                            label: str = file_label,
                        ) -> None:
                            frac = 0.05 + 0.80 * (done / total if total > 0 else 1.0)
                            progress_bar.progress(min(max(frac, 0.0), 0.85))
                            status_text.write(
                                f"Scanning `{label}` — p. {page_num} ({done} of {total})"
                            )

                        try:
                            upload_dir = tmp_path / str(idx)
                            upload_dir.mkdir(parents=True, exist_ok=True)
                            pdf_path = _save_uploaded_pdf(uploaded, upload_dir)
                            count = store.add_pdf(
                                pdf_path,
                                enable_ocr=enable_ocr,
                                page_range=parsed_range,
                                ocr_scale=1.5,
                                ocr_progress_cb=_on_ocr_progress,
                                stage_cb=status_text.write,
                            )
                        except Exception as exc:
                            _set_flash("error", f"Could not read `{file_label}`: {exc}")
                            continue

                        progress_bar.progress(1.0)
                        status_text.write(f"Finished `{file_label}`.")
                        if store.last_add_skipped:
                            _set_flash(
                                "info",
                                f"`{pdf_path.name}` is already indexed (unchanged).",
                            )
                        elif count == 0:
                            hint = (
                                "Turn on **Read scanned pages (OCR)** in Settings."
                                if not enable_ocr
                                else "No readable text found in those pages."
                            )
                            _set_flash("warning", f"`{pdf_path.name}` had no readable text. {hint}")
                        else:
                            added_files += 1
                    if added_files > 0:
                        _set_flash("success", f"Added {added_files} PDF(s) to your library.")
                index_status.update(label="Done", state="complete")
            st.rerun()

    chat_history: list[dict] = st.session_state.setdefault("chat_history", [])
    if not entries and not chat_history:
        st.info("Add a PDF on the left to get started.")

    for turn_idx, turn in enumerate(chat_history):
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            _render_assistant_message(turn, store=store, turn_id=turn_idx)

    question = st.chat_input("Ask anything from your notes...")
    if question and question.strip():
        clean_q = question.strip()
        if not entries:
            st.warning("Add a PDF on the left first.")
        elif not selected_sources:
            st.warning("Check at least one PDF on the left.")
        elif not status.running:
            st.error("Start Ollama first to get an answer.")
        elif not client.has_model(active_profile.model, status=status):
            st.error(f"Run `ollama pull {active_profile.model}` first.")
        else:
            with st.chat_message("user"):
                st.markdown(clean_q)
            with st.chat_message("assistant"):
                with st.spinner("Searching notes..."):
                    retrieval_query = _expand_followup_query(clean_q, chat_history)
                    results = retriever.retrieve(
                        retrieval_query,
                        top_k=top_k,
                        mode=retrieval_mode,
                        sources=selected_sources,
                        use_reranker=use_reranker,
                    )
                    if retriever.last_rerank_error:
                        st.caption(
                            "Smart reranking unavailable offline; using hybrid ranking."
                        )
                    page_images: list[PageImage] = []
                    if should_use_vision(
                        clean_q,
                        results,
                        mode=vision_mode,
                        model_supports_vision=active_profile.vision,
                    ):
                        page_images = collect_page_images(store, results, max_pages=2)
                    prior_turns = [(t["question"], t["answer"]) for t in chat_history[-3:]]
                    image_labels = [(img.source, img.page) for img in page_images]

                stream_placeholder = st.empty()
                streamed_parts: list[str] = []

                def _on_token(chunk: str) -> None:
                    streamed_parts.append(chunk)
                    stream_placeholder.markdown(
                        _sanitize_markdown_output("".join(streamed_parts)) + "▌"
                    )

                try:
                    answer_result = client.answer(
                        question=clean_q,
                        results=results,
                        model=active_profile.model,
                        num_ctx=active_profile.num_ctx,
                        images=[img.to_base64() for img in page_images] or None,
                        history=prior_turns or None,
                        image_labels=image_labels or None,
                        on_token=_on_token,
                        think=(bool(reasoning_enabled) if model_info.thinking else None),
                    )
                except OllamaError as exc:
                    stream_placeholder.empty()
                    st.error(str(exc))
                    return
                stream_placeholder.empty()

                image_by_key = {(img.source, img.page): img.png_bytes for img in page_images}
                turn_record = {
                    "question": clean_q,
                    "answer": answer_result.answer,
                    "found": answer_result.found,
                    "citations": list(answer_result.citations),
                    "unverified_citations": list(answer_result.unverified_citations),
                    "used_vision": answer_result.used_vision,
                    "reasoning": answer_result.reasoning,
                    "inspected_pages": [f"{img.source}, p. {img.page}" for img in page_images],
                    "sources": [
                        {
                            "source": item.chunk.source,
                            "page": item.chunk.page,
                            "text": item.chunk.text,
                            "thumb": image_by_key.get((item.chunk.source, item.chunk.page)),
                        }
                        for item in results
                    ],
                }
                _render_assistant_message(turn_record, store=store, turn_id=len(chat_history))
                chat_history.append(turn_record)
                _persist_active_session(selected_sources)
                # Keep raw PNG bytes bounded to the last 4 turns in session state.
                if len(chat_history) > 4:
                    for old_turn in chat_history[:-4]:
                        for src in old_turn.get("sources") or []:
                            src["thumb"] = None


if __name__ == "__main__":
    main()
