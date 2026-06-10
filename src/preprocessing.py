from __future__ import annotations

from src.data_loader import _compose_document_text


def normalize_text(text: str) -> str:
    collapsed = " ".join(text.split())
    return collapsed.strip()


def prepare_documents(documents: list[dict]) -> list[dict]:
    prepared: list[dict] = []
    for document in documents:
        normalized = dict(document)
        normalized["title"] = normalize_text(document["title"])
        normalized["question"] = normalize_text(document["question"])
        normalized["context"] = normalize_text(document.get("context", ""))
        normalized["answer"] = normalize_text(document["answer"])
        normalized["text"] = _compose_document_text(
            question=normalized["question"],
            answer=normalized["answer"],
            context=normalized["context"],
        )
        normalized["source"] = normalize_text(document["source"])
        prepared.append(normalized)
    return prepared
