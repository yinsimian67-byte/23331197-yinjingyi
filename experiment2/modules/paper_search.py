from pathlib import Path
import json
import numpy as np
from modules.pdf_parser import chunk_pages
from modules.text_embedding import encode_text
from config import PAPER_DB_DIR, TOP_K

META_FILE = PAPER_DB_DIR / "metadata.json"
VECTOR_FILE = PAPER_DB_DIR / "vectors.npy"


def _load():
    if not META_FILE.exists() or not VECTOR_FILE.exists():
        return [], np.empty((0, 0), dtype=np.float32)
    return json.loads(META_FILE.read_text(encoding="utf-8")), np.load(VECTOR_FILE)


def index_papers(directory: str | Path) -> int:
    records, vectors = [], []
    for pdf in sorted(Path(directory).rglob("*.pdf")):
        chunks = chunk_pages(pdf)
        if not chunks:
            continue
        embeddings = encode_text([c["text"] for c in chunks])
        for chunk, vector in zip(chunks, embeddings):
            records.append({"file": str(pdf.resolve()), "page": chunk["page"], "text": chunk["text"]})
            vectors.append(vector)
    if vectors:
        np.save(VECTOR_FILE, np.asarray(vectors, dtype=np.float32))
        META_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(records)


def search_papers(query: str, top_k: int = TOP_K) -> list[dict]:
    records, vectors = _load()
    if not records:
        raise RuntimeError("paper index is empty; run index_papers first")
    scores = vectors @ encode_text([query])[0]
    order = np.argsort(-scores)
    results, seen = [], set()
    for idx in order:
        item = records[int(idx)]
        key = (item["file"], item["page"])
        if key in seen:
            continue
        seen.add(key)
        results.append({**item, "score": round(float(scores[idx]), 4)})
        if len(results) >= top_k:
            break
    return results
