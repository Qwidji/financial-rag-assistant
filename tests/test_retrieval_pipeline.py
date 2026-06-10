from __future__ import annotations

from src.answering import NEGATIVE_ANSWER, generate_answer
from src.chunking import create_chunks
from src.data_loader import convert_frame_to_documents
from src.indexing import build_index, load_index, save_index
from src.preprocessing import prepare_documents
from src.retrieval import retrieve


def _build_artifacts(sample_frame):
    documents = prepare_documents(convert_frame_to_documents(sample_frame, dataset_name="fixture"))
    chunks = create_chunks(documents, chunk_size=40, overlap=10)
    vectorizer, matrix = build_index(chunks)
    return chunks, vectorizer, matrix


def test_index_building_round_trip(sample_frame, tmp_path):
    chunks, vectorizer, matrix = _build_artifacts(sample_frame)

    save_index(chunks, vectorizer, matrix, index_dir=tmp_path)
    loaded_chunks, loaded_vectorizer, loaded_matrix = load_index(index_dir=tmp_path)

    assert len(loaded_chunks) == len(chunks)
    assert loaded_matrix.shape == matrix.shape
    assert loaded_vectorizer.vocabulary_ == vectorizer.vocabulary_


def test_retrieval_returns_relevant_chunk(sample_frame):
    chunks, vectorizer, matrix = _build_artifacts(sample_frame)

    results = retrieve("What was Apple's net sales in 2023?", chunks, vectorizer, matrix, top_k=2)

    assert results
    assert results[0]["doc_id"] == "apple-1"
    assert results[0]["score"] > 0.2
    assert results[0]["query_overlap"] >= 0.5


def test_positive_query_returns_answer_with_sources(sample_frame):
    chunks, vectorizer, matrix = _build_artifacts(sample_frame)

    results = retrieve("How much revenue did Microsoft report in fiscal 2023?", chunks, vectorizer, matrix, top_k=2)
    response = generate_answer(results, minimum_score=0.2)

    assert "Microsoft reported revenue of $211.9 billion in fiscal 2023." in response["answer"]
    assert "Sources: microsoft-1" in response["answer"]
    assert response["sources"]
    assert response["sources"][0]["doc_id"] == "microsoft-1"


def test_negative_query_returns_refusal(sample_frame):
    chunks, vectorizer, matrix = _build_artifacts(sample_frame)

    results = retrieve("Who won the FIFA World Cup in 2022?", chunks, vectorizer, matrix, top_k=2)
    response = generate_answer(results, minimum_score=0.2)

    assert response["answer"] == NEGATIVE_ANSWER
    assert response["sources"] == []
