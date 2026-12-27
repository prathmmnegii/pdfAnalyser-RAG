"""Pipeline stage 1: PDF ingestion and text chunking."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader


@dataclass
class DocumentChunk:
    """A searchable piece of a PDF with its source page."""

    chunk_id: str
    text: str
    page: int


def extract_pages(pdf_bytes: bytes) -> List[str]:
    """Extract selectable text from each PDF page."""
    reader = PdfReader(
        io.BytesIO(pdf_bytes)
    )

    return [
        (page.extract_text() or "").strip()
        for page in reader.pages
    ]


def create_chunks(
    pages: List[str],
    words_per_chunk: int = 180,
    overlap: int = 35,
) -> List[DocumentChunk]:
    """Create overlapping, page-aware chunks."""
    chunks: List[DocumentChunk] = []

    for page_number, page_text in enumerate(
        pages,
        start=1,
    ):
        words = re.findall(
            r"\S+",
            page_text,
        )

        if not words:
            continue

        start = 0
        chunk_number = 0

        while start < len(words):
            end = min(
                start + words_per_chunk,
                len(words),
            )

            chunk_number += 1

            chunks.append(
                DocumentChunk(
                    chunk_id=(
                        f"page-{page_number}-"
                        f"chunk-{chunk_number}"
                    ),
                    text=" ".join(words[start:end]),
                    page=page_number,
                )
            )

            if end == len(words):
                break

            start = max(
                end - overlap,
                start + 1,
            )

    return chunks


def full_text(pages: List[str]) -> str:
    """Combine extracted pages into one string."""
    return "\n".join(
        page
        for page in pages
        if page
    )