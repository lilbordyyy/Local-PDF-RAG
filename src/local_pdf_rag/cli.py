"""Command-line interface for indexing and querying local PDFs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from local_pdf_rag.retriever import HybridRetriever
from local_pdf_rag.store import VectorStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-pdf-rag",
        description="Index and search local PDF files with page citations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a PDF file or a folder of PDFs.")
    index_parser.add_argument("path", help="Path to a .pdf file or a directory containing PDFs.")
    index_parser.add_argument(
        "--data-dir",
        default="data",
        help="Storage directory (default: data).",
    )
    index_parser.add_argument("--chunk-size", type=int, default=450, help="Characters per chunk.")
    index_parser.add_argument("--overlap", type=int, default=60, help="Overlap between chunks.")

    query_parser = subparsers.add_parser("query", help="Search indexed PDFs for matching chunks.")
    query_parser.add_argument("question", help="Search query text.")
    query_parser.add_argument(
        "--data-dir",
        default="data",
        help="Storage directory (default: data).",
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

    list_parser = subparsers.add_parser("list", help="List indexed PDFs in the library.")
    list_parser.add_argument(
        "--data-dir",
        default="data",
        help="Storage directory (default: data).",
    )

    delete_parser = subparsers.add_parser("delete", help="Delete a PDF from the library.")
    delete_parser.add_argument("source", help="PDF filename to delete (e.g. notes.pdf).")
    delete_parser.add_argument(
        "--data-dir",
        default="data",
        help="Storage directory (default: data).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    store = VectorStore(data_dir=args.data_dir)

    if args.command == "index":
        target = Path(args.path)
        if not target.exists():
            print(f"Error: path not found: {target}")
            return 1
        if target.is_file():
            pdf_files = [target]
        else:
            pdf_files = sorted(p for p in target.glob("*.pdf") if p.is_file())
        if not pdf_files:
            print(f"No PDF files found at: {target}")
            return 1

        total_chunks = 0
        for pdf_file in pdf_files:
            count = store.add_pdf(pdf_file, chunk_size=args.chunk_size, overlap=args.overlap)
            total_chunks += count
            print(f"Indexed {pdf_file.name}: {count} chunk(s)")
        print(f"Total indexed: {total_chunks} chunk(s) from {len(pdf_files)} file(s)")
        return 0

    if args.command == "query":
        retriever = HybridRetriever(store)
        results = retriever.retrieve(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            sources=args.sources,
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
