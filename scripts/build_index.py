from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import create_chunks
from src.data_loader import build_or_load_documents
from src.indexing import build_index, save_index
from src.preprocessing import prepare_documents


def main() -> None:
    documents = build_or_load_documents()
    prepared_documents = prepare_documents(documents)
    chunks = create_chunks(prepared_documents)
    vectorizer, matrix = build_index(chunks)
    save_index(chunks, vectorizer, matrix)

    print(f"Documents loaded: {len(prepared_documents)}")
    print(f"Chunks created: {len(chunks)}")
    print("Index saved to indexes/")


if __name__ == "__main__":
    main()
