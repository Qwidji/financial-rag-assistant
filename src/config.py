from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATASET_PATH = DATA_DIR / "datasets.json"
DEMO_QUESTIONS_PATH = DATA_DIR / "demo_questions.json"
INDEX_DIR = PROJECT_ROOT / "indexes"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
VECTORIZER_PATH = INDEX_DIR / "vectorizer.joblib"
TFIDF_MATRIX_PATH = INDEX_DIR / "tfidf_matrix.npz"
METADATA_PATH = INDEX_DIR / "metadata.json"

CHUNK_SIZE_WORDS = 90
CHUNK_OVERLAP_WORDS = 20
TOP_K = 3
MIN_ACCEPTABLE_SCORE = 0.20
MIN_QUERY_OVERLAP = 0.50
MIN_SECONDARY_SCORE = 0.10
