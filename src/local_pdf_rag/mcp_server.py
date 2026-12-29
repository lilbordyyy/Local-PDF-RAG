"""Optional read-only local stdio Model Context Protocol (MCP) server."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import pymupdf

from local_pdf_rag.config import DEFAULT_DATA_DIR
from local_pdf_rag.ingest import Chunk, extract_pages
from local_pdf_rag.retriever import CrossEncoderReranker, HybridRetriever, Reranker, RetrievalMode
from local_pdf_rag.store import VectorStore, _chunk_sort_key
from local_pdf_rag.vision import render_page_png_bytes

MCP_INSTALL_HINT = (
    "MCP extra is not installed. Run `uv sync --extra mcp` to enable `local-pdf-rag mcp`."
)
SERVER_NAME = "local-pdf-rag"
MAX_TOP_K = 25
MIN_DPI = 36
MAX_DPI = 300
MIN_MAX_DIM = 128
MAX_MAX_DIM = 2048

logger = logging.getLogger(__name__)


class MissingMcpDependencyError(ImportError):
    """Raised when the optional `mcp` extra is not installed."""


@dataclass(frozen=True)
class PageReadResult:
    """Extracted text and optional rendered PNG for a single indexed PDF page."""

    source: str
    page: int
    total_pages: int
    citation: str
    text: str
    png_bytes: bytes | None = None


def _import_mcp_sdk() -> tuple[Any, Any, Any]:
    """Import MCP server class, Image helper, and ToolAnnotations across mcp v1.x and v2.x."""
    try:
        from mcp.server.mcpserver import Image, MCPServer
        from mcp.types import ToolAnnotations

        return MCPServer, Image, ToolAnnotations
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP, Image
            from mcp.types import ToolAnnotations

            return FastMCP, Image, ToolAnnotations
        except ImportError as exc:
            raise MissingMcpDependencyError(MCP_INSTALL_HINT) from exc


def _configure_stderr_logging() -> None:
    """Keep all logging and third-party progress bars off stdout for stdio JSON-RPC safety."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")

    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            stream=sys.stderr,
            level=logging.WARNING,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return

    for handler in root.handlers:
        if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
            handler.setStream(sys.stderr)


def _validate_source_name(source: str) -> str:
    """Validate that source is a plain filename with no path traversal or separators."""
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    cleaned = source.strip()
    win_path = PureWindowsPath(cleaned)
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or ".." in cleaned
        or bool(win_path.drive)
        or win_path.name != cleaned
        or PurePosixPath(cleaned).name != cleaned
    ):
        raise ValueError(f"Invalid source filename: {source!r}")
    return cleaned


class PdfLibraryMcpService:
    """Read-only PDF library operations exposed through the local MCP server."""

    def __init__(
        self,
        store: VectorStore,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self._reranker = reranker
        self._retriever = HybridRetriever(store, reranker=reranker)
        self._lock = threading.RLock()

    def _get_retriever(self, need_reranker: bool) -> HybridRetriever:
        if need_reranker and self._retriever.reranker is None:
            if self._reranker is None:
                self._reranker = CrossEncoderReranker()
            self._retriever.reranker = self._reranker
        return self._retriever

    def _resolve_stored_pdf(self, source: str) -> Path | None:
        """Resolve source through VectorStore._safe_files_path without escaping files_dir."""
        safe_id = self.store._manifest.get(source)
        if not safe_id:
            return None
        candidate = self.store._safe_files_path(safe_id, ".pdf")
        if candidate is None or not candidate.exists() or not candidate.is_file():
            return None
        return candidate

    def _indexed_page_chunks(self, source: str, page: int) -> list[str]:
        if not self.store.db_path.exists():
            return []
        with self.store._db_connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT chunk_id, source, page, text FROM chunks "
                "WHERE source = ? AND page = ?",
                (source, page),
            ).fetchall()
        matching = [Chunk(str(r[0]), str(r[1]), int(r[2]), str(r[3])) for r in rows]
        matching.sort(key=_chunk_sort_key)
        return [chunk.text for chunk in matching if chunk.text.strip()]

    def _indexed_source_pages(self, source: str) -> list[int]:
        if not self.store.db_path.exists():
            return []
        with self.store._db_connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT DISTINCT page FROM chunks WHERE source = ? ORDER BY page",
                (source,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def list_pdfs(self) -> dict[str, Any]:
        """List all indexed PDFs in the library, reloading on external index changes."""
        with self._lock, contextlib.redirect_stdout(sys.stderr):
            entries = self.store.list_pdfs()
            pdfs = []
            for entry in entries:
                source = str(entry["source"])
                pdfs.append(
                    {
                        "source": source,
                        "pages": int(entry["pages"]),
                        "chunks": int(entry["chunks"]),
                        "has_pdf_file": self._resolve_stored_pdf(source) is not None,
                    }
                )
        return {"count": len(pdfs), "pdfs": pdfs}

    def search_pdfs(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        sources: list[str] | None = None,
        rerank: bool = False,
    ) -> dict[str, Any]:
        """Search indexed PDFs and return ranked passages with [filename, p. X] citations."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= MAX_TOP_K):
            raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
        if mode not in ("hybrid", "semantic"):
            raise ValueError(f"Unsupported retrieval mode: {mode!r} (use 'hybrid' or 'semantic')")

        validated_sources: list[str] | None = None
        if sources is not None:
            validated_sources = [_validate_source_name(src) for src in sources]

        clean_query = query.strip()
        with self._lock, contextlib.redirect_stdout(sys.stderr):
            retriever = self._get_retriever(need_reranker=bool(rerank))
            results = retriever.retrieve(
                clean_query,
                top_k=top_k,
                mode=mode,
                sources=validated_sources,
                use_reranker=bool(rerank),
            )
            rerank_error = retriever.last_rerank_error

        hits = [
            {
                "rank": rank,
                "citation": f"[{item.chunk.source}, p. {item.chunk.page}]",
                "source": item.chunk.source,
                "page": item.chunk.page,
                "score": round(float(item.score), 4),
                "text": item.chunk.text,
            }
            for rank, item in enumerate(results, start=1)
        ]
        payload: dict[str, Any] = {
            "query": clean_query,
            "mode": mode,
            "reranked": bool(rerank and rerank_error is None),
            "count": len(hits),
            "results": hits,
        }
        if rerank and rerank_error:
            payload["rerank_warning"] = (
                "Reranker unavailable; returned hybrid/semantic ranking."
            )
        return payload

    def read_pdf_page(
        self,
        source: str,
        page: int,
        include_image: bool = False,
        dpi: int = 130,
        max_dim: int = 1280,
    ) -> PageReadResult:
        """Read extracted text (and optional PNG image) for a 1-indexed page of an indexed PDF."""
        clean_source = _validate_source_name(source)
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError(f"page must be an integer >= 1, got {page!r}")
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not (MIN_DPI <= dpi <= MAX_DPI):
            raise ValueError(f"dpi must be an integer between {MIN_DPI} and {MAX_DPI}")
        if (
            isinstance(max_dim, bool)
            or not isinstance(max_dim, int)
            or not (MIN_MAX_DIM <= max_dim <= MAX_MAX_DIM)
        ):
            raise ValueError(
                f"max_dim must be an integer between {MIN_MAX_DIM} and {MAX_MAX_DIM}"
            )

        with self._lock, contextlib.redirect_stdout(sys.stderr):
            self.store.reload()
            if clean_source not in self.store._manifest:
                raise ValueError(f"PDF not found in library: {clean_source}")

            pdf_path = self._resolve_stored_pdf(clean_source)
            citation = f"[{clean_source}, p. {page}]"

            if pdf_path is None:
                if include_image:
                    raise ValueError(
                        f"Local PDF file for '{clean_source}' is not available to render an image."
                    )
                source_pages = self._indexed_source_pages(clean_source)
                if not source_pages or page not in source_pages:
                    max_p = max(source_pages) if source_pages else 0
                    raise ValueError(
                        f"Page {page} not found in indexed chunks for '{clean_source}' "
                        f"(indexed pages up to {max_p})."
                    )
                text = "\n\n".join(self._indexed_page_chunks(clean_source, page))
                return PageReadResult(
                    source=clean_source,
                    page=page,
                    total_pages=max(source_pages),
                    citation=citation,
                    text=text,
                    png_bytes=None,
                )

            with pymupdf.open(str(pdf_path)) as doc:
                if doc.is_encrypted and not doc.authenticate(""):
                    raise ValueError(f"PDF is password-protected: {clean_source}")
                total_pages = len(doc)

            if page > total_pages:
                raise ValueError(
                    f"Page {page} out of range for '{clean_source}' ({total_pages} pages)."
                )

            extracted = extract_pages(
                pdf_path,
                enable_ocr=False,
                page_range=(page, page),
            )
            page_text = extracted[0][1] if extracted else ""
            if len(page_text) < 20:
                indexed_fallback = self._indexed_page_chunks(clean_source, page)
                if indexed_fallback:
                    page_text = "\n\n".join(indexed_fallback)

            png_bytes = (
                render_page_png_bytes(pdf_path, page_num=page, dpi=dpi, max_dim=max_dim)
                if include_image
                else None
            )
            return PageReadResult(
                source=clean_source,
                page=page,
                total_pages=total_pages,
                citation=citation,
                text=page_text,
                png_bytes=png_bytes,
            )


def _format_page_read_result(result: PageReadResult) -> str:
    body = result.text or "(No extractable text on this page.)"
    return f"{result.citation} (page {result.page} of {result.total_pages})\n\n{body}"


def create_mcp_server(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    store: VectorStore | None = None,
    reranker: Reranker | None = None,
) -> Any:
    """Create a read-only local MCP server exposing list_pdfs, search_pdfs, and read_pdf_page."""
    server_cls, image_cls, tool_annotations_cls = _import_mcp_sdk()
    _configure_stderr_logging()

    with contextlib.redirect_stdout(sys.stderr):
        active_store = store if store is not None else VectorStore(data_dir=data_dir)
        service = PdfLibraryMcpService(active_store, reranker=reranker)

    init_sig = inspect.signature(server_cls.__init__)
    server_kwargs: dict[str, Any] = {}
    if "instructions" in init_sig.parameters:
        server_kwargs["instructions"] = (
            "Read-only offline PDF library. Always preserve exact [filename, p. X] citations "
            "from search_pdfs and read_pdf_page."
        )
    server = server_cls(SERVER_NAME, **server_kwargs)

    tool_sig = inspect.signature(server.tool)
    base_tool_kwargs: dict[str, Any] = {}
    if "annotations" in tool_sig.parameters:
        base_tool_kwargs["annotations"] = tool_annotations_cls.model_validate(
            {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            }
        )

    @server.tool(**base_tool_kwargs)
    def list_pdfs() -> dict[str, Any]:
        """List all indexed PDFs in the local offline library with page and chunk counts."""
        return service.list_pdfs()

    @server.tool(**base_tool_kwargs)
    def search_pdfs(
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "semantic"] = "hybrid",
        sources: list[str] | None = None,
        rerank: bool = False,
    ) -> dict[str, Any]:
        """Search indexed PDFs using hybrid (BM25 + FAISS) or semantic retrieval with citations."""
        return service.search_pdfs(
            query=query,
            top_k=top_k,
            mode=mode,
            sources=sources,
            rerank=rerank,
        )

    read_tool_kwargs = dict(base_tool_kwargs)
    if "structured_output" in tool_sig.parameters:
        read_tool_kwargs["structured_output"] = False

    @server.tool(**read_tool_kwargs)
    def read_pdf_page(
        source: str,
        page: int,
        include_image: bool = False,
        dpi: int = 130,
        max_dim: int = 1280,
    ) -> list[Any]:
        """Read extracted text for a 1-indexed PDF page and optionally attach a rendered PNG."""
        result = service.read_pdf_page(
            source=source,
            page=page,
            include_image=include_image,
            dpi=dpi,
            max_dim=max_dim,
        )
        content: list[Any] = [_format_page_read_result(result)]
        if result.png_bytes is not None:
            content.append(image_cls(data=result.png_bytes, format="png"))
        return content

    return server


def run_mcp_server(data_dir: Path | str = DEFAULT_DATA_DIR) -> None:
    """Start the read-only local MCP server over stdio transport only."""
    server = create_mcp_server(data_dir=data_dir)
    logger.info("Starting %s stdio MCP server (data_dir=%s)", SERVER_NAME, data_dir)
    server.run(transport="stdio")
