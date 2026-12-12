"""Text cleaning utilities for textbook and technical PDF extraction."""

import re
from typing import List

# Strip recurring running headers/footers while preserving actual "Chapter N" headings.
HEADER_PATTERNS = [
    r"Science\s*\d*",
    r"Reprint\s*\d{4}-\d{2}",
    r"NCERT\s*",
    r"^\d+$",
]
SENTENCE_END = re.compile(r"[.!?:;]$")


def clean_text(text: str) -> str:
    """Remove boilerplate page headers/numbers and repair hyphenated line breaks."""
    for pattern in HEADER_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_paragraphs(lines: List[str]) -> List[str]:
    """Recombine wrapped PDF lines into complete sentence-terminated paragraphs."""
    if not lines:
        return []
    paragraphs, current = [], ""
    for line in lines:
        cleaned = clean_text(line)
        if not cleaned:
            continue
        if current and not SENTENCE_END.search(current):
            current += " " + cleaned
        else:
            if current:
                paragraphs.append(current)
            current = cleaned
    if current:
        paragraphs.append(current)
    return paragraphs
