"""Command-line interface for indexing, searching, asking, and chatting with local PDFs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_pdf_rag.config import (
    DEFAULT_ACTIVE_PROFILE_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OLLAMA_URL,
    HardwareProfile,
    load_active_profile,
)

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120

if TYPE_CHECKING:
    from local_pdf_rag.llm import AnswerResult, ModelInfo, OllamaClient
    from local_pdf_rag.retriever import CrossEncoderReranker, HybridRetriever, RetrievalMode
    from local_pdf_rag.store import VectorStore
    from local_pdf_rag.vision import VisionMode


def __getattr__(name: str) -> Any:
    """Lazy-load heavy runtime classes so CLI --help stays fast while keeping patch seams."""
    if name == "VectorStore":
        from local_pdf_rag.store import VectorStore

        return VectorStore
    if name == "CrossEncoderReranker":
        from local_pdf_rag.retriever import CrossEncoderReranker

        return CrossEncoderReranker
    if name == "OllamaClient":
        from local_pdf_rag.llm import OllamaClient

        return OllamaClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_store_cls() -> type[VectorStore]:
    cls = globals().get("VectorStore")
    if cls is not None:
        return cls
    from local_pdf_rag.store import VectorStore as _VectorStore

    return _VectorStore


def _get_reranker_cls() -> type[CrossEncoderReranker]:
    cls = globals().get("CrossEncoderReranker")
    if cls is not None:
        return cls
    from local_pdf_rag.retriever import CrossEncoderReranker as _CrossEncoderReranker

    return _CrossEncoderReranker


def _get_ollama_client_cls() -> type[OllamaClient]:
    cls = globals().get("OllamaClient")
    if cls is not None:
        return cls
    from local_pdf_rag.llm import OllamaClient as _OllamaClient

    return _OllamaClient


def _build_parser() -> argparse.ArgumentParser:
    default_data = str(DEFAULT_DATA_DIR)
    parser = argparse.ArgumentParser(
        prog="local-pdf-rag",
        description="Index, search, and ask questions about local PDF files with page citations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a PDF file or a folder of PDFs.")
    index_parser.add_argument("path", help="Path to a .pdf file or a directory containing PDFs.")
    index_parser.add_argument(
        "--data-dir",
        default=default_data,
        help=f"Storage directory (default: {default_data}).",
    )
    index_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Characters per chunk.",
    )
    index_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Overlap between chunks.",
    )
    index_parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR fallback for scanned/image-only PDF pages.",
    )
    index_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index PDFs even when their SHA-256 hash is unchanged.",
    )
    index_parser.add_argument(
        "--pages",
        help="Index only a 1-indexed page range (for example '1-15' or '7').",
    )

    query_parser = subparsers.add_parser("query", help="Search indexed PDFs for matching chunks.")
    query_parser.add_argument("question", help="Search query text.")
    query_parser.add_argument(
        "--data-dir",
        default=default_data,
        help=f"Storage directory (default: {default_data}).",
    )
    query_parser.add_argument("--top-k", type=int, default=5, help="Maximum number of results.")
    query_parser.add_argument(
        "--mode",
        choices=("hybrid", "semantic"),
        default="hybrid",
        help="Retrieval mode: hybrid (BM25 + FAISS RRF) or semantic (FAISS only).",
    )
    query_parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help="Restrict results to this PDF filename (repeatable).",
    )
    query_parser.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank candidate chunks using the local CPU cross-encoder.",
    )
    query_parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output for scripts.",
    )

    for command in ("ask", "chat"):
        command_parser = subparsers.add_parser(
            command,
            help=(
                "Ask a grounded question with verified page citations."
                if command == "ask"
                else "Start an interactive multi-turn grounded Q&A session."
            ),
        )
        if command == "ask":
            command_parser.add_argument(
                "question",
                help="Question to answer from the indexed PDFs.",
            )
        else:
            command_parser.add_argument(
                "question",
                nargs="?",
                help="Optional first question to start the chat session.",
            )
        command_parser.add_argument(
            "--data-dir",
            default=default_data,
            help=f"Storage directory (default: {default_data}).",
        )
        command_parser.add_argument("--model", help="Local Ollama model name.")
        command_parser.add_argument(
            "--ollama-url",
            default=DEFAULT_OLLAMA_URL,
            help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_URL}).",
        )
        command_parser.add_argument(
            "--top-k",
            type=int,
            default=None,
            help="Maximum number of chunks to retrieve (defaults to active profile top_k).",
        )
        command_parser.add_argument(
            "--mode",
            choices=("hybrid", "semantic"),
            default="hybrid",
            help="Retrieval mode: hybrid (BM25 + FAISS RRF) or semantic (FAISS only).",
        )
        command_parser.add_argument(
            "--source",
            action="append",
            dest="sources",
            help="Restrict answers to this PDF filename (repeatable).",
        )
        command_parser.add_argument(
            "--rerank",
            action="store_true",
            help="Rerank candidate chunks using the local CPU cross-encoder.",
        )
        command_parser.add_argument(
            "--vision",
            choices=("auto", "always", "off"),
            default="auto",
            help="Send up to 2 page images to Vision-capable Ollama models.",
        )
        command_parser.add_argument(
            "--think",
            action="store_true",
            help="Enable and display reasoning traces on thinking-capable models.",
        )
        if command == "ask":
            command_parser.add_argument(
                "--json",
                action="store_true",
                help="Print one structured JSON result instead of live streaming text.",
            )
            command_parser.add_argument(
                "--html-out",
                help="Write a self-contained interactive HTML citation report to this file.",
            )

    list_parser = subparsers.add_parser("list", help="List indexed PDFs in the library.")
    list_parser.add_argument(
        "--data-dir",
        default=default_data,
        help=f"Storage directory (default: {default_data}).",
    )

    delete_parser = subparsers.add_parser("delete", help="Delete a PDF from the library.")
    delete_parser.add_argument("source", help="PDF filename to delete (e.g. notes.pdf).")
    delete_parser.add_argument(
        "--data-dir",
        default=default_data,
        help=f"Storage directory (default: {default_data}).",
    )

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start the local read-only stdio MCP server (requires `uv sync --extra mcp`).",
    )
    mcp_parser.add_argument(
        "--data-dir",
        default=default_data,
        help=f"Storage directory (default: {default_data}).",
    )

    return parser


def _resolve_num_ctx(profile: HardwareProfile, model_info: ModelInfo) -> int:
    """Cap context window at the hardware preset budget to prevent local GPU OOM."""
    if model_info.context_length is not None and model_info.context_length > 0:
        return min(profile.num_ctx, model_info.context_length)
    return profile.num_ctx


def _print_answer_footer(
    answer: AnswerResult,
    inspected_pages: list[str],
    *,
    streamed: bool,
    show_reasoning: bool,
) -> None:
    """Print fallback answer text (when not streamed) plus verified citations."""
    if not streamed:
        print(answer.answer)
    else:
        sys.stdout.write("\n")
    if answer.found:
        if answer.citations:
            cited = " · ".join(f"[{c}]" for c in answer.citations)
            print(f"Citations: {cited}")
        if answer.used_vision and inspected_pages:
            print(f"Inspected visually: {' · '.join(inspected_pages)}")
        if answer.unverified_citations:
            unverified = " · ".join(f"[{c}]" for c in answer.unverified_citations)
            print(f"Warning: unverified references: {unverified}", file=sys.stderr)
    if show_reasoning and answer.reasoning:
        print(f"Reasoning:\n{answer.reasoning}")


def _run_grounded_turn(
    *,
    store: VectorStore,
    retriever: HybridRetriever,
    client: OllamaClient,
    profile: HardwareProfile,
    model: str,
    model_info: ModelInfo,
    question: str,
    top_k: int,
    mode: RetrievalMode,
    sources: list[str] | None,
    rerank: bool,
    vision: VisionMode,
    show_reasoning: bool,
    history: list[tuple[str, str]] | None = None,
    json_output: bool = False,
) -> tuple[AnswerResult, list[str], bool]:
    from local_pdf_rag.llm import expand_followup_query
    from local_pdf_rag.vision import collect_page_images, should_use_vision

    prior_questions = [q for q, _ in history] if history else []
    retrieval_query = expand_followup_query(question, prior_questions)
    results = retriever.retrieve(
        retrieval_query,
        top_k=top_k,
        mode=mode,
        sources=sources,
        use_reranker=rerank,
    )
    page_images = []
    if should_use_vision(
        question,
        results,
        mode=vision,
        model_supports_vision=model_info.vision,
    ):
        page_images = collect_page_images(store, results, max_pages=2)

    streamed = False

    def _on_token(chunk: str) -> None:
        nonlocal streamed
        streamed = True
        sys.stdout.write(chunk)
        sys.stdout.flush()

    think_param: bool | None = bool(show_reasoning) if model_info.thinking else None
    num_ctx = _resolve_num_ctx(profile, model_info)
    answer = client.answer(
        question=question,
        results=results,
        model=model,
        num_ctx=num_ctx,
        images=[img.to_base64() for img in page_images] or None,
        history=history[-3:] if history else None,
        image_labels=[(img.source, img.page) for img in page_images] or None,
        on_token=None if json_output else _on_token,
        think=think_param,
    )
    inspected_pages = [f"{img.source}, p. {img.page}" for img in page_images]
    return answer, inspected_pages, streamed


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from local_pdf_rag.mcp_server import MissingMcpDependencyError, run_mcp_server
        from local_pdf_rag.store import EmbeddingModelMismatchError

        try:
            run_mcp_server(data_dir=args.data_dir)
        except (MissingMcpDependencyError, EmbeddingModelMismatchError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    from local_pdf_rag.store import EmbeddingModelMismatchError

    store_cls = _get_store_cls()
    try:
        store = store_cls(data_dir=args.data_dir)
    except EmbeddingModelMismatchError as exc:
        print(f"Error: {exc}")
        return 1

    if args.command == "index":
        from local_pdf_rag.ingest import list_pdf_files, parse_page_range
        target = Path(args.path)
        if not target.exists():
            print(f"Error: path not found: {target}")
            return 1
        page_range = None
        if args.pages:
            try:
                page_range = parse_page_range(args.pages)
            except ValueError as exc:
                print(f"Error: {exc}")
                return 1
        if target.is_file():
            pdf_files = [target]
        else:
            pdf_files = list_pdf_files(target)
        if not pdf_files:
            print(f"No PDF files found at: {target}")
            return 1

        existing = {entry["source"] for entry in store.list_pdfs()}
        total_chunks = 0
        skipped = 0
        failed = 0
        with store.batch():
            for pdf_file in pdf_files:
                try:
                    if page_range is None and not args.force and store.is_pdf_unchanged(pdf_file):
                        skipped += 1
                        print(
                            f"Skipped {pdf_file.name}: unchanged (pass --force to re-index)."
                        )
                        continue
                    if pdf_file.name in existing:
                        if page_range is not None:
                            print(
                                f"Note: merging pages {page_range[0]}-{page_range[1]} into "
                                f"existing indexed PDF '{pdf_file.name}'"
                            )
                        else:
                            print(f"Note: replacing existing indexed PDF '{pdf_file.name}'")
                    count = store.add_pdf(
                        pdf_file,
                        chunk_size=args.chunk_size,
                        overlap=args.overlap,
                        enable_ocr=not args.no_ocr,
                        force=args.force,
                        page_range=page_range,
                    )
                except Exception as exc:
                    failed += 1
                    print(f"Failed {pdf_file.name}: {exc}")
                    continue
                if store.last_add_skipped:
                    skipped += 1
                    print(f"Skipped {pdf_file.name}: unchanged (pass --force to re-index).")
                    continue
                if count == 0:
                    print(
                        f"Warning: {pdf_file.name} produced 0 chunks (possibly scanned/image-only)."
                    )
                else:
                    print(f"Indexed {pdf_file.name}: {count} chunk(s)")
                total_chunks += count
                existing.add(pdf_file.name)
        indexed_files = len(pdf_files) - failed - skipped
        parts = [f"Total indexed: {total_chunks} chunk(s) from {indexed_files} file(s)"]
        if skipped:
            parts.append(f"({skipped} unchanged skipped)")
        if failed:
            parts.append(f"({failed} failed)")
        print(" ".join(parts))
        return 1 if failed == len(pdf_files) else 0

    if args.command == "query":
        from local_pdf_rag.retriever import HybridRetriever

        reranker = _get_reranker_cls()() if args.rerank else None
        retriever = HybridRetriever(store, reranker=reranker)
        results = retriever.retrieve(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            sources=args.sources,
            use_reranker=bool(args.rerank),
        )
        if args.json:
            payload = {
                "query": args.question,
                "mode": args.mode,
                "count": len(results),
                "results": [
                    {
                        "rank": rank,
                        "source": result.chunk.source,
                        "page": result.chunk.page,
                        "citation": f"[{result.chunk.source}, p. {result.chunk.page}]",
                        "score": round(float(result.score), 4),
                        "text": result.chunk.text,
                    }
                    for rank, result in enumerate(results, start=1)
                ],
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        if not results:
            print("No matching chunks found.")
            return 0
        for rank, result in enumerate(results, start=1):
            snippet = result.chunk.text
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            print(
                f"{rank}. [{result.chunk.source}, p. {result.chunk.page}] "
                f"(score: {result.score:.4f})\n   {snippet}"
            )
        return 0

    if args.command in {"ask", "chat"}:
        from local_pdf_rag.llm import OllamaError
        from local_pdf_rag.retriever import HybridRetriever

        profile = load_active_profile(DEFAULT_ACTIVE_PROFILE_PATH)
        model = args.model or profile.model
        top_k = args.top_k if args.top_k is not None else profile.top_k
        client = _get_ollama_client_cls()(base_url=args.ollama_url)
        status = client.check_status()
        if not status.running:
            print(f"Error: {status.error or 'Ollama is not running.'}", file=sys.stderr)
            return 1
        if not client.has_model(model, status=status):
            print(
                f"Error: Model '{model}' is not installed. Run `ollama pull {model}` first.",
                file=sys.stderr,
            )
            return 1

        is_preset_model = model == profile.model and profile.custom_model is None
        fallback_vision = profile.vision if is_preset_model else None
        fallback_ctx = profile.num_ctx if is_preset_model else None
        model_info = client.get_model_info(
            model,
            fallback_vision=fallback_vision,
            fallback_context_length=fallback_ctx,
        )
        reranker = _get_reranker_cls()() if args.rerank else None
        retriever = HybridRetriever(store, reranker=reranker)

        if args.command == "ask":
            try:
                answer, inspected_pages, streamed = _run_grounded_turn(
                    store=store,
                    retriever=retriever,
                    client=client,
                    profile=profile,
                    model=model,
                    model_info=model_info,
                    question=args.question,
                    top_k=top_k,
                    mode=args.mode,
                    sources=args.sources,
                    rerank=bool(args.rerank),
                    vision=args.vision,
                    show_reasoning=bool(args.think),
                    json_output=bool(args.json),
                )
            except OllamaError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1

            if args.html_out:
                from local_pdf_rag.grounding import build_html_evidence_report

                out_path = Path(args.html_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                report_session = {
                    "title": args.question[:60].strip() or "local-pdf-rag Evidence Report",
                    "active_sources": list(args.sources or []),
                    "turns": [
                        {
                            "question": args.question,
                            "answer": answer.answer,
                            "sources": [
                                {
                                    "source": item.chunk.source,
                                    "page": item.chunk.page,
                                    "text": item.chunk.text,
                                }
                                for item in answer.sources
                            ],
                        }
                    ],
                }
                out_path.write_text(
                    build_html_evidence_report(report_session),
                    encoding="utf-8",
                )

            if args.json:
                from local_pdf_rag.grounding import ground_answer

                grounded_spans = ground_answer(answer.answer, answer.sources)
                payload = {
                    "question": args.question,
                    "answer": answer.answer,
                    "found": answer.found,
                    "model": answer.model,
                    "citations": list(answer.citations),
                    "unverified_citations": list(answer.unverified_citations),
                    "used_vision": answer.used_vision,
                    "inspected_pages": inspected_pages,
                    "reasoning": answer.reasoning,
                    "grounded_spans": [
                        {
                            "claim": span.claim,
                            "source": span.source,
                            "page": span.page,
                            "start": span.start,
                            "end": span.end,
                            "matched_text": span.matched_text,
                            "status": span.status,
                            "score": span.score,
                        }
                        for span in grounded_spans
                    ],
                    "sources": [
                        {
                            "source": item.chunk.source,
                            "page": item.chunk.page,
                            "score": round(float(item.score), 4),
                            "text": item.chunk.text,
                        }
                        for item in answer.sources
                    ],
                }
                print(json.dumps(payload, ensure_ascii=False))
                return 0

            _print_answer_footer(
                answer,
                inspected_pages,
                streamed=streamed,
                show_reasoning=bool(args.think),
            )
            return 0

        history: list[tuple[str, str]] = []
        pending_question = args.question
        if pending_question:
            print(f"You: {pending_question}")
        else:
            print(f"Connected to {model}. Type /clear to reset history or exit to quit.")
        while True:
            if pending_question is not None:
                question = pending_question.strip()
                pending_question = None
            else:
                try:
                    question = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
            if not question:
                continue
            lowered = question.lower()
            if lowered in {"exit", "quit", "/exit", "/quit"}:
                return 0
            if lowered == "/clear":
                history.clear()
                print("Cleared conversation history.")
                continue
            try:
                answer, inspected_pages, streamed = _run_grounded_turn(
                    store=store,
                    retriever=retriever,
                    client=client,
                    profile=profile,
                    model=model,
                    model_info=model_info,
                    question=question,
                    top_k=top_k,
                    mode=args.mode,
                    sources=args.sources,
                    rerank=bool(args.rerank),
                    vision=args.vision,
                    show_reasoning=bool(args.think),
                    history=history,
                    json_output=False,
                )
            except OllamaError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                continue
            _print_answer_footer(
                answer,
                inspected_pages,
                streamed=streamed,
                show_reasoning=bool(args.think),
            )
            history.append((question, answer.answer))
            history = history[-3:]

    if args.command == "list":
        entries = store.list_pdfs()
        if not entries:
            print("Library is empty.")
            return 0
        for entry in entries:
            print(f"- {entry['source']} ({entry['pages']} page(s), {entry['chunks']} chunk(s))")
        return 0

    if args.command == "delete":
        removed = store.delete_pdf(args.source)
        if not removed:
            print(f"PDF not found in library: {args.source}")
            return 1
        print(f"Deleted {args.source} from library.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
