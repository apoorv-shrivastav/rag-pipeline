"""Text cleaning and metadata extraction.

The preprocessor runs after loading and before chunking. It standardises
whitespace and pulls out structural cues (markdown section headers) that
chunkers can use to set chunk metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Match markdown ATX headings: "# title", "## subtitle", up to "######".
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    char_offset: int  # offset of the heading line in the cleaned text


def clean_text(text: str) -> str:
    """Normalise whitespace and strip control noise without losing structure."""
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse trailing whitespace on each line
    text = _TRAILING_WS_RE.sub("\n", text)
    # Collapse runs of blank lines down to two
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def extract_headings(text: str) -> list[Heading]:
    """Return all markdown headings in document order."""
    out: list[Heading] = []
    for m in _HEADING_RE.finditer(text):
        out.append(Heading(level=len(m.group(1)), text=m.group(2).strip(), char_offset=m.start()))
    return out


def heading_for_offset(headings: list[Heading], offset: int) -> str | None:
    """Return the most recent heading at or before `offset`, if any."""
    current: Heading | None = None
    for h in headings:
        if h.char_offset <= offset:
            current = h
        else:
            break
    return current.text if current else None
