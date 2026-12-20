"""Local Ollama HTTP client with strict page-citation grounding."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from local_pdf_rag.config import DEFAULT_OLLAMA_URL
from local_pdf_rag.store import SearchResult

NOT_FOUND_MESSAGE = (
    "The indexed PDFs do not contain enough information to answer this question."
)

CITATION_PATTERN = re.compile(r"\[([^\]\n]+,\s*p\.\s*\d+)\]")


class OllamaError(RuntimeError):
    """Raised when the local Ollama server cannot complete a request."""


@dataclass(frozen=True)
class OllamaStatus:
    """Live connectivity and model status for a local Ollama server."""

    running: bool
    models: list[str]
    error: str | None = None


@dataclass(frozen=True)
class AnswerResult:
    """Grounded LLM answer with extracted inline citations and retrieved chunks."""

    answer: str
    citations: list[str]
    sources: list[SearchResult]
    model: str
    found: bool


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks with exact [filename, p. X] headers."""
    blocks: list[str] = []
    for item in results:
        header = f"[{item.chunk.source}, p. {item.chunk.page}]"
        blocks.append(f"{header}\n{item.chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Build a strict grounding prompt enforcing inline [filename, p. X] citations."""
    context = format_context(results)
    return (
        "You are a study assistant. Answer the question using ONLY the source excerpts below.\n"
        "Rules:\n"
        "1. Every factual statement must include an inline citation in the exact format "
        "[filename, p. X] copied from the excerpt headers.\n"
        "2. Do not use outside knowledge, invent facts, or guess missing page numbers.\n"
        "3. If the excerpts do not contain the answer, reply with this exact sentence:\n"
        f"{NOT_FOUND_MESSAGE}\n\n"
        "Source excerpts:\n"
        f"{context}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


def extract_citations(text: str) -> list[str]:
    """Extract unique inline [filename, p. X] citations while preserving order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_PATTERN.findall(text):
        normalized = " ".join(match.split())
        if normalized not in seen:
            seen.add(normalized)
            citations.append(normalized)
    return citations


def _is_not_found(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    phrases = (
        "do not contain enough information",
        "does not contain enough information",
        "do not contain the answer",
        "does not contain the answer",
        "not mentioned in the provided",
        "not found in the provided",
    )
    return any(phrase in lowered for phrase in phrases)


class OllamaClient:
    """Minimal HTTP client for a local Ollama instance (no cloud APIs)."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_status(self, timeout: float = 3.0) -> OllamaStatus:
        """Check whether Ollama is reachable and list locally pulled models."""
        url = f"{self.base_url}/api/tags"
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            return OllamaStatus(running=False, models=[], error=f"Cannot reach Ollama: {exc}")
        except (TimeoutError, OSError, json.JSONDecodeError) as exc:
            return OllamaStatus(running=False, models=[], error=str(exc))

        raw_models = data.get("models", [])
        models = sorted(str(item["name"]) for item in raw_models if "name" in item)
        return OllamaStatus(running=True, models=models)

    def has_model(self, model: str, status: OllamaStatus | None = None) -> bool:
        """Return True if the requested model (or its :latest tag) is available locally."""
        current = status if status is not None else self.check_status()
        if not current.running:
            return False
        candidates = {model}
        if ":" not in model:
            candidates.add(f"{model}:latest")
        return any(name in candidates for name in current.models)

    def generate(
        self,
        prompt: str,
        model: str,
        num_ctx: int = 3072,
        temperature: float = 0.1,
    ) -> str:
        """Send a non-streaming generation request to Ollama /api/generate."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": num_ctx,
                "temperature": temperature,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise OllamaError(f"Ollama HTTP {exc.code}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc
        except (TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

        if "response" not in data:
            raise OllamaError("Ollama response missing 'response' field.")
        return str(data["response"]).strip()

    def answer(
        self,
        question: str,
        results: list[SearchResult],
        model: str,
        num_ctx: int = 3072,
        temperature: float = 0.1,
    ) -> AnswerResult:
        """Answer a question strictly from retrieved PDF chunks."""
        if not results:
            return AnswerResult(
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                sources=[],
                model=model,
                found=False,
            )

        prompt = build_prompt(question, results)
        raw_answer = self.generate(
            prompt=prompt,
            model=model,
            num_ctx=num_ctx,
            temperature=temperature,
        )
        if _is_not_found(raw_answer):
            return AnswerResult(
                answer=NOT_FOUND_MESSAGE,
                citations=[],
                sources=results,
                model=model,
                found=False,
            )

        citations = extract_citations(raw_answer)
        return AnswerResult(
            answer=raw_answer,
            citations=citations,
            sources=results,
            model=model,
            found=True,
        )
