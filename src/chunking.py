from __future__ import annotations

from typing import List


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """Split text into overlapping character chunks.

    This is intentionally simple and dependency-free. It tries to avoid cutting
    words by snapping chunk ends to nearby whitespace.
    """

    if not isinstance(text, str):
        return []

    value = text.strip()
    if not value:
        return []

    if chunk_size <= 0:
        return [value]

    if chunk_overlap < 0:
        chunk_overlap = 0
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: List[str] = []
    start = 0
    length = len(value)

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            window_start = max(start + int(chunk_size * 0.6), start)
            window = value[window_start:end]
            last_space = window.rfind(" ")
            if last_space != -1:
                end = window_start + last_space

        chunk = value[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        start = max(0, end - chunk_overlap)

    return chunks
