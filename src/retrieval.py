from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import MIN_ACCEPTABLE_SCORE, MIN_QUERY_OVERLAP, TOP_K


def _tokenize(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if token not in ENGLISH_STOP_WORDS and len(token) > 1
    }


def _query_overlap_ratio(query: str, candidate_question: str) -> float:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    candidate_tokens = _tokenize(candidate_question)
    return len(query_tokens & candidate_tokens) / len(query_tokens)


def retrieve(query: str, chunks: list[dict], vectorizer: object, matrix: object, top_k: int = TOP_K) -> list[dict]:
    query_vector = vectorizer.transform([query])
    scores = (matrix @ query_vector.T).toarray().ravel()

    results: list[dict] = []
    for index, raw_score in enumerate(scores):
        score = float(raw_score)
        if score <= 0:
            continue

        query_overlap = _query_overlap_ratio(query, chunks[index]["question"])
        result = dict(chunks[index])
        result["score"] = score
        result["query_overlap"] = query_overlap
        results.append(result)

    results.sort(key=lambda result: (result["query_overlap"], result["score"]), reverse=True)
    return results[:top_k]


def has_sufficient_context(
    results: list[dict],
    minimum_score: float = MIN_ACCEPTABLE_SCORE,
    minimum_query_overlap: float = MIN_QUERY_OVERLAP,
) -> bool:
    if not results:
        return False

    top_result = results[0]
    return top_result["score"] >= minimum_score and top_result.get("query_overlap", 0.0) >= minimum_query_overlap
