# Financial Reports RAG Assistant

Financial Reports RAG Assistant is a small educational RAG project for answering financial questions from the Kaggle dataset **Financial Q&A - 10k**. The project loads the dataset, normalizes each record into a simple internal schema, chunks the content, builds a TF-IDF index, retrieves the most relevant chunks, and returns an answer only when the retrieved evidence is strong enough.

## Final Dataset

Primary dataset for the final submission:

- Kaggle dataset: [Financial Q&A - 10k](https://www.kaggle.com/datasets/yousefsaeedian/financial-q-and-a-10k)
- Expected raw file location: `data/raw/Data_ret.csv`
- Current local raw file: [data/raw/Data_ret.csv](/Users/qwidji/Desktop/RAG assistent “Financial Q&A - 10k”/data/raw/Data_ret.csv)

The current repository has been built and tested against `data/raw/Data_ret.csv`.

## Optional Fallback Data

The repository also includes `data/datasets.json` as an optional schema-compatible fallback dataset.

- It is used only when no supported raw dataset file is found in `data/raw/`.
- It exists to keep the project runnable without requiring the Kaggle export.
- For the final submission, the intended dataset is `data/raw/Data_ret.csv`.

## Final Build Snapshot

Using the Kaggle CSV in `data/raw/Data_ret.csv`, the current build produced:

- Documents loaded: `1917`
- Chunks created: `4632`
- Indexed vocabulary size: `21690`

## Project Purpose

This project demonstrates a complete homework-sized RAG pipeline:

- ingestion
- preprocessing
- chunking
- index building
- retrieval
- refusal handling
- Streamlit UI

## Internal Document Schema

Each dataset record is converted into:

- `id`
- `title`
- `question`
- `context`
- `answer`
- `text`
- `source`

The searchable text is composed as:

```text
Question: ...
Context: ...
Answer: ...
```

## Retrieval And Refusal Logic

The final app uses real retrieved scores from the TF-IDF index and refuses when the top match is too weak.

- Top-score threshold: `0.20`
- Minimum query-token overlap with the matched question: `0.50`
- Refusal message: `I cannot answer this question based on the provided dataset.`

This keeps positive dataset-backed questions answerable while still refusing unrelated questions.

## Final Demo Questions

Positive demo questions:

1. What was Absa's B-BBEE level in South Africa in 2019?
2. What was the average age 40-49 years in Absa in 2021?
3. What was Sasol's volatile organic compounds (VOC) indicator of performance in 2022?

Negative demo question:

1. Who won the FIFA World Cup in 2022?

## Project Structure

```text
app/
  main.py
data/
  demo_questions.json
  raw/
    Data_ret.csv
  datasets.json
indexes/
scripts/
  build_index.py
src/
  answering.py
  chunking.py
  config.py
  data_loader.py
  indexing.py
  preprocessing.py
  retrieval.py
tests/
README.md
SUBMISSION.md
pyproject.toml
```

## Run Commands

Run these commands from the project root:

```bash
uv sync
uv run python scripts/build_index.py
uv run pytest
uv run streamlit run app/main.py
```

## Kaggle Dataset Setup

1. Download the Kaggle dataset manually.
2. Place the CSV at `data/raw/Data_ret.csv`.
3. Rebuild the index:

```bash
uv run python scripts/build_index.py
```

Supported raw formats:

- `.csv`
- `.json`
- `.jsonl`
- `.parquet`

The loader prefers the clean `Question` column when present, carries the `Context` column into the indexed text, and reads the answer from the dataset value column.

## Tests

The test suite currently covers:

- dataset loading
- document conversion
- question-column selection over prompt wrappers
- chunking
- index save/load round-trip
- positive retrieval with sources
- negative-query refusal behavior

Run the tests with:

```bash
uv run pytest
```

## Streamlit UI

The Streamlit app in [app/main.py](/Users/qwidji/Desktop/RAG assistent “Financial Q&A - 10k”/app/main.py) includes:

- a text input for financial questions
- final answer rendering
- refusal handling for weak retrieval
- retrieved sources with scores
- demo questions in the sidebar

## Limitations

- The retriever is TF-IDF based, so it depends on lexical overlap rather than semantic embeddings.
- Answer generation is intentionally extractive and grounded in the retrieved dataset rows.
- Retrieval quality still depends on the quality and consistency of the Kaggle export.
- The bundled fallback file is optional convenience data, not the primary final dataset.
