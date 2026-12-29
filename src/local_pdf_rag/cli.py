"""Command-line interface for indexing and querying local PDFs."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from local_pdf_rag.config import DEFAULT_DATA_DIR
from local_pdf_rag.ingest import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, list_pdf_files
from local_pdf_rag.retriever import CrossEncoderReranker, HybridRetriever
from local_pdf_rag.store import EmbeddingModelMismatchError, VectorStore


def _build_parser() -> argparse.ArgumentParser:
    default_data = str(DEFAULT_DATA_DIR)
    parser = argparse.ArgumentParser(
        prog="local-pdf-rag",
        description="Index and search local PDF files with page citations.",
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from local_pdf_rag.mcp_server import MissingMcpDependencyError, run_mcp_server

        try:
            run_mcp_server(data_dir=args.data_dir)
        except (MissingMcpDependencyError, EmbeddingModelMismatchError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        store = VectorStore(data_dir=args.data_dir)
    except EmbeddingModelMismatchError as exc:
        print(f"Error: {exc}")
        return 1

    if args.command == "index":
        target = Path(args.path)
        if not target.exists():
            print(f"Error: path not found: {target}")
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
                    if not args.force and store.is_pdf_unchanged(pdf_file):
                        skipped += 1
                        print(
                            f"Skipped {pdf_file.name}: unchanged (pass --force to re-index)."
                        )
                        continue
                    if pdf_file.name in existing:
                        print(f"Note: replacing existing indexed PDF '{pdf_file.name}'")
                    count = store.add_pdf(
                        pdf_file,
                        chunk_size=args.chunk_size,
                        overlap=args.overlap,
                        enable_ocr=not args.no_ocr,
                        force=args.force,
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
        reranker = CrossEncoderReranker() if args.rerank else None
        retriever = HybridRetriever(store, reranker=reranker)
        results = retriever.retrieve(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            sources=args.sources,
            use_reranker=bool(args.rerank),
        )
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
