from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from src.config import PROCESSED_DATASET_PATH, RAW_DATA_DIR


QUESTION_COLUMNS = ("question", "questions", "query", "prompt")
CONTEXT_COLUMNS = ("context", "contexts", "excerpt", "passage")
ANSWER_COLUMNS = ("answer", "answers", "response", "completion", "value")
TITLE_COLUMNS = ("title", "company", "topic", "category", "section")
SOURCE_COLUMNS = ("source", "url", "document", "filename", "file")
ID_COLUMNS = ("id", "record_id", "row_id", "index", "unnamed_0")


def discover_raw_dataset(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    if not raw_dir.exists():
        return None

    candidates = sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".jsonl", ".parquet"}
    )
    return candidates[0] if candidates else None


def load_dataset_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            for value in payload.values():
                if isinstance(value, list):
                    return pd.DataFrame(value)
        return pd.DataFrame(payload)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def _normalize_name(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.strip().lower())
    return normalized.strip("_")


def _pick_column(columns: Iterable[str], allowed_names: Sequence[str]) -> str | None:
    normalized_to_original = {_normalize_name(column): column for column in columns}
    for candidate in allowed_names:
        if candidate in normalized_to_original:
            return normalized_to_original[candidate]
    return None


def _compose_document_text(question: str, answer: str, context: str = "") -> str:
    parts = [f"Question: {question}"]
    if context:
        parts.append(f"Context: {context}")
    parts.append(f"Answer: {answer}")
    return "\n".join(parts)


def convert_frame_to_documents(df: pd.DataFrame, dataset_name: str = "financial-q-and-a-10k") -> list[dict]:
    question_col = _pick_column(df.columns, QUESTION_COLUMNS)
    context_col = _pick_column(df.columns, CONTEXT_COLUMNS)
    answer_col = _pick_column(df.columns, ANSWER_COLUMNS)
    title_col = _pick_column(df.columns, TITLE_COLUMNS)
    source_col = _pick_column(df.columns, SOURCE_COLUMNS)
    id_col = _pick_column(df.columns, ID_COLUMNS)

    if not question_col or not answer_col:
        raise ValueError(
            "The raw dataset must contain question and answer columns. "
            f"Available columns: {list(df.columns)}"
        )

    documents: list[dict] = []
    for row_number, row in enumerate(df.to_dict(orient="records"), start=1):
        question = str(row.get(question_col, "")).strip()
        context = str(row.get(context_col, "")).strip() if context_col else ""
        answer = str(row.get(answer_col, "")).strip()
        if not question or not answer:
            continue

        document_id = str(row.get(id_col) or f"{dataset_name}-{row_number}")
        default_title = question[:80].rstrip(" ?.") or "Financial Q&A record"
        title = str(row.get(title_col) or default_title).strip()
        source = str(row.get(source_col) or dataset_name).strip()
        text = _compose_document_text(question=question, answer=answer, context=context)

        documents.append(
            {
                "id": document_id,
                "title": title,
                "question": question,
                "context": context,
                "answer": answer,
                "text": text,
                "source": source,
            }
        )

    return documents


def save_documents(documents: list[dict], destination: Path = PROCESSED_DATASET_PATH) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(documents, handle, indent=2, ensure_ascii=False)


def load_documents(path: Path = PROCESSED_DATASET_PATH) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_or_load_documents(
    raw_dir: Path = RAW_DATA_DIR,
    processed_path: Path = PROCESSED_DATASET_PATH,
) -> list[dict]:
    raw_path = discover_raw_dataset(raw_dir)
    if raw_path:
        frame = load_dataset_frame(raw_path)
        documents = convert_frame_to_documents(frame, dataset_name=raw_path.stem)
        save_documents(documents, processed_path)
        return documents

    if processed_path.exists():
        return load_documents(processed_path)

    raise FileNotFoundError(
        "No raw dataset file was found in data/raw and data/datasets.json does not exist."
    )
