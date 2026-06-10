from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": "apple-1",
                "title": "Apple fiscal 2023",
                "question": "What was Apple's net sales in fiscal 2023?",
                "context": "Apple reported annual results for fiscal 2023.",
                "answer": "Apple reported net sales of $383.3 billion in fiscal 2023.",
                "source": "fixture",
            },
            {
                "id": "microsoft-1",
                "title": "Microsoft fiscal 2023",
                "question": "How much revenue did Microsoft report in fiscal 2023?",
                "context": "Microsoft reported annual results for fiscal 2023.",
                "answer": "Microsoft reported revenue of $211.9 billion in fiscal 2023.",
                "source": "fixture",
            },
            {
                "id": "amazon-1",
                "title": "Amazon AWS 2023",
                "question": "What were Amazon's AWS net sales in 2023?",
                "context": "Amazon disclosed AWS net sales for 2023.",
                "answer": "Amazon Web Services generated $90.8 billion in net sales in 2023.",
                "source": "fixture",
            },
        ]
    )
