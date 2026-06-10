from __future__ import annotations

from src.config import MIN_ACCEPTABLE_SCORE, MIN_SECONDARY_SCORE
from src.retrieval import has_sufficient_context

NEGATIVE_ANSWER = "I cannot answer this question based on the provided dataset."


def _format_primary_answer(result: dict) -> str:
    answer = str(result["answer"]).strip()
    question = str(result.get("question", "")).strip()

    if answer and answer[-1] in ".!?":
        answer_text = answer
    else:
        answer_text = f"The dataset answer is {answer}."

    if question:
        return f"{answer_text}\n\nMatched question: {question}"
    return answer_text


def generate_answer(results: list[dict], minimum_score: float = MIN_ACCEPTABLE_SCORE) -> dict:
    if not has_sufficient_context(results, minimum_score=minimum_score):
        return {"answer": NEGATIVE_ANSWER, "sources": []}

    top_result = results[0]
    supporting_sources = []
    seen_docs: set[str] = set()
    for result in results:
        if result["score"] < MIN_SECONDARY_SCORE or result["doc_id"] in seen_docs:
            continue
        supporting_sources.append(
            {
                "doc_id": result["doc_id"],
                "title": result["title"],
                "source": result["source"],
                "score": round(result["score"], 4),
                "question": result["question"],
                "context": result.get("context", ""),
                "text": result["text"],
            }
        )
        seen_docs.add(result["doc_id"])

    cited_ids = ", ".join(source["doc_id"] for source in supporting_sources)
    answer = _format_primary_answer(top_result)
    if cited_ids:
        answer = f"{answer}\n\nSources: {cited_ids}"

    return {"answer": answer, "sources": supporting_sources}
