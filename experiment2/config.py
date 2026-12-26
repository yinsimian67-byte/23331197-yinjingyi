from pathlib import Path
import os

ROOT = Path(os.getenv("EXPERIMENT2_ROOT", Path(__file__).resolve().parent))
DATA_DIR = ROOT / "data"
PAPER_DIR = DATA_DIR / "papers"
IMAGE_DIR = DATA_DIR / "coco128" / "images" / "train2017"
TEST_PAPER_DIR = DATA_DIR / "test-papers"
DATABASE_DIR = ROOT / "database"
PAPER_DB_DIR = DATABASE_DIR / "paper_db"
IMAGE_DB_DIR = DATABASE_DIR / "image_db"
OUTPUT_DIR = ROOT / "output"

TEXT_MODEL = os.getenv("TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "openai/clip-vit-base-patch32")
TOP_K = int(os.getenv("TOP_K", "10"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

for path in (PAPER_DIR, IMAGE_DIR, TEST_PAPER_DIR, PAPER_DB_DIR, IMAGE_DB_DIR, OUTPUT_DIR):
    path.mkdir(parents=True, exist_ok=True)
