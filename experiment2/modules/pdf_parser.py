from pathlib import Path
from pypdf import PdfReader
from config import CHUNK_SIZE, CHUNK_OVERLAP


def extract_pages(pdf_path: str | Path) -> list[dict]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("\x00", " ").strip()
        if text:
            pages.append({"page": page_no, "text": text})
    return pages


def chunk_pages(pdf_path: str | Path) -> list[dict]:
    chunks = []
    for page in extract_pages(pdf_path):
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"page": page["page"], "text": chunk})
            if end >= len(text):
                break
            start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks
