"""Document segmentation into retrievable source units."""

from __future__ import annotations

import re
from typing import Iterator


SECTION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Section|Rule|ধারা|নিয়ম)\s*[-–]?\s*(\d+[A-Za-z]?)\s*[:\.]?\s*",
    re.MULTILINE | re.IGNORECASE,
)


def segment_text(text: str, document_id: str) -> list[dict[str, str]]:
    """Split statutory text into section/rule-level units."""
    matches = list(SECTION_PATTERN.finditer(text))
    if not matches:
        return [{"title": document_id, "chapter": "", "section_or_rule": "", "text": text.strip()}]

    segments: list[dict[str, str]] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_or_rule = match.group(1)
        segment_text = text[start:end].strip()
        if segment_text:
            segments.append(
                {
                    "title": document_id,
                    "chapter": "",
                    "section_or_rule": section_or_rule,
                    "text": segment_text,
                }
            )
    return segments


def iter_paragraphs(text: str) -> Iterator[str]:
    for block in text.split("\n\n"):
        block = block.strip()
        if block:
            yield block
