from __future__ import annotations

import json
from pathlib import Path

import joblib
from scipy.sparse import save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CHUNKS_PATH, INDEX_DIR, METADATA_PATH, TFIDF_MATRIX_PATH, VECTORIZER_PATH


def _resolve_paths(index_dir: Path) -> dict[str, Path]:
    if index_dir == INDEX_DIR:
        return {
            "vectorizer": VECTORIZER_PATH,
            "matrix": TFIDF_MATRIX_PATH,
            "chunks": CHUNKS_PATH,
            "metadata": METADATA_PATH,
        }
    return {
        "vectorizer": index_dir / "vectorizer.joblib",
        "matrix": index_dir / "tfidf_matrix.npz",
        "chunks": index_dir / "chunks.json",
        "metadata": index_dir / "metadata.json",
    }


def build_index(chunks: list[dict]) -> tuple[TfidfVectorizer, object]:
    if not chunks:
        raise ValueError("Cannot build an index from an empty chunk list.")
    texts = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def save_index(
    chunks: list[dict],
    vectorizer: TfidfVectorizer,
    matrix: object,
    index_dir: Path = INDEX_DIR,
) -> None:
    paths = _resolve_paths(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, paths["vectorizer"])
    save_npz(paths["matrix"], matrix)
    with paths["chunks"].open("w", encoding="utf-8") as handle:
        json.dump(chunks, handle, indent=2, ensure_ascii=False)
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump({"chunk_count": len(chunks), "vocabulary_size": len(vectorizer.vocabulary_)}, handle, indent=2)


def load_index(index_dir: Path = INDEX_DIR) -> tuple[list[dict], TfidfVectorizer, object]:
    paths = _resolve_paths(index_dir)
    vectorizer = joblib.load(paths["vectorizer"])
    matrix = load_npz(paths["matrix"])
    with paths["chunks"].open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    return chunks, vectorizer, matrix
