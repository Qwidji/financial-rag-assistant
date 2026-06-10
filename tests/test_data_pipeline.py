from __future__ import annotations

import pandas as pd

from src.chunking import chunk_text, create_chunks
from src.data_loader import convert_frame_to_documents, load_dataset_frame
from src.preprocessing import prepare_documents


def test_load_dataset_frame_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        [{"question": "Q1", "answer": "A1"}, {"question": "Q2", "answer": "A2"}]
    ).to_csv(csv_path, index=False)

    frame = load_dataset_frame(csv_path)

    assert list(frame.columns) == ["question", "answer"]
    assert len(frame) == 2


def test_convert_frame_to_documents_creates_internal_schema(sample_frame):
    documents = convert_frame_to_documents(sample_frame, dataset_name="fixture")

    assert len(documents) == 3
    assert documents[0]["id"] == "apple-1"
    assert documents[0]["text"].startswith("Question:")
    assert "Context:" in documents[0]["text"]
    assert set(documents[0].keys()) == {"id", "title", "question", "context", "answer", "text", "source"}


def test_convert_frame_to_documents_prefers_question_column_over_prompt():
    frame = pd.DataFrame(
        [
            {
                "question": "What was the gross margin?",
                "prompt": "[INST] full prompt wrapper [/INST]",
                "context": "Gross margin was discussed in the report.",
                "answer": "42%",
            }
        ]
    )

    documents = convert_frame_to_documents(frame, dataset_name="fixture")

    assert documents[0]["question"] == "What was the gross margin?"
    assert documents[0]["context"] == "Gross margin was discussed in the report."
    assert "[INST]" not in documents[0]["text"]


def test_chunking_creates_multiple_overlapping_chunks():
    text = " ".join(f"token{i}" for i in range(1, 181))

    chunks = chunk_text(text, chunk_size=60, overlap=10)

    assert len(chunks) >= 3
    assert "token1" in chunks[0]
    assert "token51" in chunks[1]


def test_create_chunks_preserves_document_metadata(sample_frame):
    documents = prepare_documents(convert_frame_to_documents(sample_frame, dataset_name="fixture"))

    chunks = create_chunks(documents, chunk_size=20, overlap=5)

    assert chunks
    assert chunks[0]["doc_id"] == "apple-1"
    assert chunks[0]["context"] == "Apple reported annual results for fiscal 2023."
    assert "Question:" in chunks[0]["text"]
