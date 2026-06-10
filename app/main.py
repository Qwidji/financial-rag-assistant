from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.answering import NEGATIVE_ANSWER, generate_answer
from src.config import DEMO_QUESTIONS_PATH
from src.indexing import load_index
from src.retrieval import retrieve


@st.cache_resource
def load_artifacts():
    return load_index()


def load_demo_questions() -> dict:
    with DEMO_QUESTIONS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    st.set_page_config(page_title="Financial Reports RAG Assistant", page_icon="📊", layout="centered")
    st.title("Financial Reports RAG Assistant")
    st.write("Ask a financial question and the assistant will answer only from the indexed dataset.")

    with st.sidebar:
        st.header("Demo Questions")
        demos = load_demo_questions()
        st.subheader("Positive")
        for question in demos["positive"]:
            st.write(f"- {question}")
        st.subheader("Negative")
        st.write(f"- {demos['negative']}")

    try:
        chunks, vectorizer, matrix = load_artifacts()
    except FileNotFoundError:
        st.error("Index files were not found. Run `uv run python scripts/build_index.py` first.")
        return

    query = st.text_input("Your question")
    if not query:
        return

    results = retrieve(query, chunks, vectorizer, matrix)
    response = generate_answer(results)

    st.subheader("Answer")
    if response["answer"] == NEGATIVE_ANSWER:
        st.warning(response["answer"])
    else:
        st.success(response["answer"])

    st.subheader("Retrieved Sources")
    if not response["sources"]:
        st.write("No reliable supporting chunks were found.")
        return

    for source in response["sources"]:
        with st.expander(f"{source['doc_id']} | score={source['score']}"):
            st.write(f"**Title:** {source['title']}")
            st.write(f"**Matched question:** {source['question']}")
            st.write(f"**Source:** {source['source']}")
            st.write(source["text"])


if __name__ == "__main__":
    main()
