"""Document loaders.

Each loader takes a path and returns a `Document` carrying raw text plus
provenance metadata. We keep the interface synchronous and file-based; if you
need URL or S3 sources, write a thin adapter that downloads to a temp file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from rag_pipeline.observability.logger import get_logger

log = get_logger("ingest.loader")

_TEXT_EXTS = {".txt", ".md", ".markdown", ".rst"}
_HTML_EXTS = {".html", ".htm"}
_PDF_EXTS = {".pdf"}


@dataclass
class Document:
    """A single source document, pre-chunking."""

    text: str
    source: str  # absolute path or URI
    metadata: dict[str, Any] = field(default_factory=dict)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001
            log.warning("pdf_page_extract_failed", extra={"path": str(path), "page": i, "err": str(exc)})
    return "\n\n".join(pages)


def load_file(path: Path) -> Document | None:
    """Load a single file. Returns None if the format is unsupported.

    We swallow per-file errors and log them — one bad file should not kill an
    ingest run over a large corpus.
    """
    ext = path.suffix.lower()
    try:
        if ext in _TEXT_EXTS:
            text = _load_text(path)
        elif ext in _HTML_EXTS:
            text = _load_html(path)
        elif ext in _PDF_EXTS:
            text = _load_pdf(path)
        else:
            log.debug("skipping_unsupported", extra={"path": str(path), "ext": ext})
            return None
    except Exception as exc:  # noqa: BLE001
        log.error("load_failed", extra={"path": str(path), "err": str(exc)})
        return None

    if not text.strip():
        log.warning("empty_document", extra={"path": str(path)})
        return None

    return Document(
        text=text,
        source=str(path.resolve()),
        metadata={
            "filename": path.name,
            "extension": ext,
            "size_bytes": path.stat().st_size,
        },
    )


def load_path(path: str | Path) -> Iterable[Document]:
    """Yield Documents from a file or recursively from a directory."""
    p = Path(path)
    if p.is_file():
        doc = load_file(p)
        if doc is not None:
            yield doc
        return
    if not p.is_dir():
        raise FileNotFoundError(f"Path not found: {p}")
    for child in sorted(p.rglob("*")):
        if child.is_file():
            doc = load_file(child)
            if doc is not None:
                yield doc
