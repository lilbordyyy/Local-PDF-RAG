"""Streamlit web UI for local-pdf-rag."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from local_pdf_rag.config import (
    DEFAULT_ACTIVE_PROFILE_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OLLAMA_URL,
    load_active_profile,
    load_profiles,
    save_active_profile,
)
from local_pdf_rag.llm import OllamaClient, OllamaError
from local_pdf_rag.retriever import HybridRetriever, RetrievalMode
from local_pdf_rag.store import VectorStore

TIER_ORDER = ("minimum", "recommended", "best")


def _get_store() -> VectorStore:
    if "vector_store" not in st.session_state:
        st.session_state["vector_store"] = VectorStore(data_dir=DEFAULT_DATA_DIR)
    return st.session_state["vector_store"]


def _get_retriever(store: VectorStore) -> HybridRetriever:
    if "retriever" not in st.session_state:
        st.session_state["retriever"] = HybridRetriever(store)
    return st.session_state["retriever"]


def _ordered_profile_keys(profiles: dict) -> list[str]:
    keys = [k for k in TIER_ORDER if k in profiles]
    for k in profiles:
        if k not in keys:
            keys.append(k)
    return keys


def _save_uploaded_pdf(uploaded_file, target_dir: Path) -> Path:
    safe_name = Path(uploaded_file.name).name
    dest = target_dir / safe_name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def main() -> None:
    st.set_page_config(page_title="local-pdf-rag", layout="wide")
    st.title("local-pdf-rag")
    st.caption("Local offline PDF Q&A with exact page citations.")

    store = _get_store()
    retriever = _get_retriever(store)
    profiles = load_profiles()
    active_profile = load_active_profile(DEFAULT_ACTIVE_PROFILE_PATH)
    client = OllamaClient(base_url=DEFAULT_OLLAMA_URL)

    with st.sidebar:
        st.header("Hardware Tier")
        keys = _ordered_profile_keys(profiles)
        default_index = keys.index(active_profile.id) if active_profile.id in keys else 0
        selected_key = st.selectbox(
            "Select preset",
            options=keys,
            index=default_index,
            format_func=lambda k: profiles[k].label,
        )
        selected_profile = profiles[selected_key]
        if selected_profile.id != active_profile.id:
            save_active_profile(selected_profile, DEFAULT_ACTIVE_PROFILE_PATH)
            active_profile = selected_profile

        st.caption(
            f"Model: `{active_profile.model}` ({active_profile.approx_memory})  \n"
            f"Context: `{active_profile.num_ctx}` | Default top_k: `{active_profile.top_k}`"
        )

        # Live Ollama status check
        status = client.check_status()
        if not status.running:
            st.error("Ollama is not running at localhost:11434.")
            st.caption("Start Ollama, then refresh this page.")
        elif client.has_model(active_profile.model, status=status):
            st.success(f"Ollama ready: `{active_profile.model}`")
        else:
            st.warning(
                f"Ollama is running, but `{active_profile.model}` is not pulled.\n\n"
                f"Run: `ollama pull {active_profile.model}`"
            )

        top_k = st.slider(
            "Retrieved chunks (top_k)",
            min_value=1,
            max_value=8,
            value=min(max(active_profile.top_k, 1), 8),
        )
        mode_label = st.radio(
            "Retrieval mode",
            options=["Hybrid (BM25 + Semantic)", "Semantic Only"],
            index=0,
        )
        retrieval_mode: RetrievalMode = (
            "hybrid" if mode_label.startswith("Hybrid") else "semantic"
        )

        st.divider()
        st.header("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Add PDF files to your library",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index uploaded PDFs", type="primary"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                total_chunks = 0
                with st.spinner("Extracting text and building local CPU embeddings..."):
                    for uploaded in uploaded_files:
                        pdf_path = _save_uploaded_pdf(uploaded, tmp_path)
                        total_chunks += store.add_pdf(pdf_path)
            st.success(f"Indexed {len(uploaded_files)} file(s), {total_chunks} chunk(s).")
            st.rerun()

        st.divider()
        st.header("Library")
        entries = store.list_pdfs()
        selected_sources: list[str] = []
        if not entries:
            st.info("No PDFs indexed yet.")
        else:
            st.caption("Check the PDFs to search:")
            for entry in entries:
                source = str(entry["source"])
                col_check, col_del = st.columns([4, 1])
                with col_check:
                    checked = st.checkbox(
                        f"{source} ({entry['pages']}p, {entry['chunks']}c)",
                        value=True,
                        key=f"filter::{source}",
                    )
                    if checked:
                        selected_sources.append(source)
                with col_del:
                    if st.button("Del", key=f"del::{source}", help=f"Delete {source}"):
                        store.delete_pdf(source)
                        st.rerun()

    # Main view
    question = st.text_input(
        "Ask a question about your PDFs",
        placeholder="Example: What is the formula for kinetic energy?",
    )
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked and question.strip():
        if not entries:
            st.warning("Upload and index at least one PDF in the sidebar first.")
        elif not selected_sources:
            st.warning("Select at least one PDF checkbox in the sidebar.")
        elif not status.running:
            st.error("Cannot answer because Ollama is not running at localhost:11434.")
        elif not client.has_model(active_profile.model, status=status):
            st.error(
                f"Model `{active_profile.model}` is not installed. "
                f"Run `ollama pull {active_profile.model}` first."
            )
        else:
            with st.spinner("Searching library and generating grounded answer..."):
                results = retriever.retrieve(
                    question,
                    top_k=top_k,
                    mode=retrieval_mode,
                    sources=selected_sources,
                )
                try:
                    answer_result = client.answer(
                        question=question,
                        results=results,
                        model=active_profile.model,
                        num_ctx=active_profile.num_ctx,
                    )
                except OllamaError as exc:
                    st.error(str(exc))
                    return

            st.subheader("Answer")
            if answer_result.found:
                st.markdown(answer_result.answer)
                if answer_result.citations:
                    st.caption(
                        "Citations: " + ", ".join(f"`[{c}]`" for c in answer_result.citations)
                    )
                else:
                    st.warning("No inline [filename, p. X] citations detected in the response.")
            else:
                st.info(answer_result.answer)

            with st.expander(f"Retrieved Sources ({len(results)})", expanded=False):
                if not results:
                    st.write("No matching chunks found.")
                for idx, item in enumerate(results, start=1):
                    st.markdown(
                        f"**{idx}. [{item.chunk.source}, p. {item.chunk.page}]** "
                        f"— score: `{item.score:.4f}`"
                    )
                    st.write(item.chunk.text)
                    if idx < len(results):
                        st.divider()


if __name__ == "__main__":
    main()
