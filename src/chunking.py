from __future__ import annotations

from src.config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def create_chunks(documents: list[dict], chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[dict]:
    chunks: list[dict] = []
    for document in documents:
        text_chunks = chunk_text(document["text"], chunk_size=chunk_size, overlap=overlap)
        for index, chunk in enumerate(text_chunks, start=1):
            chunks.append(
                {
                    "chunk_id": f"{document['id']}::chunk-{index}",
                    "doc_id": document["id"],
                    "title": document["title"],
                    "question": document["question"],
                    "context": document.get("context", ""),
                    "answer": document["answer"],
                    "text": chunk,
                    "source": document["source"],
                }
            )
    return chunks
