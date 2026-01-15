from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "complaints.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "complaints_clean.csv"
FILTERED_DATA_PATH = DATA_DIR / "filtered_complaints.csv"
SAMPLED_DATA_PATH = PROCESSED_DIR / "complaints_sample.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_IMAGES_DIR = REPORTS_DIR / "images"
TASK1_REPORT_PATH = REPORTS_DIR / "task1_summary.md"
TASK2_REPORT_PATH = REPORTS_DIR / "task2_summary.md"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation.md"
FINAL_REPORT_PATH = REPORTS_DIR / "final_report.md"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
FAISS_CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.csv.gz"

# Canonical product categories used throughout the project.
PRODUCT_CATEGORIES = [
	"Credit Cards",
	"Personal Loans",
	"Savings Accounts",
	"Money Transfers",
]
