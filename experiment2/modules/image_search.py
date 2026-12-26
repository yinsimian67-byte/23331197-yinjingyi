from pathlib import Path
import json
import numpy as np
from modules.image_embedding import encode_images, encode_queries
from config import IMAGE_DB_DIR, TOP_K

META_FILE = IMAGE_DB_DIR / "metadata.json"
VECTOR_FILE = IMAGE_DB_DIR / "vectors.npy"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def index_images(directory: str | Path) -> int:
    paths = sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not paths:
        return 0
    vectors = encode_images(paths)
    META_FILE.write_text(json.dumps([{"file": str(p.resolve())} for p in paths], ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(VECTOR_FILE, vectors.astype(np.float32))
    return len(paths)


def search_images(query: str, top_k: int = TOP_K) -> list[dict]:
    if not META_FILE.exists() or not VECTOR_FILE.exists():
        raise RuntimeError("image index is empty; run index_images first")
    metadata = json.loads(META_FILE.read_text(encoding="utf-8"))
    vectors = np.load(VECTOR_FILE)
    scores = vectors @ encode_queries([query])[0]
    order = np.argsort(-scores)[:top_k]
    return [{**metadata[int(i)], "score": round(float(scores[i]), 4)} for i in order]
