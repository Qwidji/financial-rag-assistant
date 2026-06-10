# Submission Notes

This repository is prepared for final homework submission.

## Dataset Used

- Primary dataset: `data/raw/Data_ret.csv`
- Source: Kaggle `Financial Q&A - 10k`
- Optional fallback only: `data/datasets.json`

## Final Commands

```bash
uv sync
uv run python scripts/build_index.py
uv run pytest
uv run streamlit run app/main.py
```

## Final Retrieval Settings

- Similarity threshold: `0.20`
- Minimum query overlap with matched question: `0.50`

## Final Demo Questions

Positive:

1. What was Absa's B-BBEE level in South Africa in 2019?
2. What was the average age 40-49 years in Absa in 2021?
3. What was Sasol's volatile organic compounds (VOC) indicator of performance in 2022?

Negative:

1. Who won the FIFA World Cup in 2022?

## Verification Snapshot

- Documents loaded: `1917`
- Chunks created: `4632`
- Tests passed: `9`

## Included Deliverables

- data loading and preprocessing
- chunking and TF-IDF indexing
- retrieval and refusal behavior
- Streamlit app
- tests
- final README documentation
