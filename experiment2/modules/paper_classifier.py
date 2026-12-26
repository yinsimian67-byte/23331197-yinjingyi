from pathlib import Path
import shutil
from modules.pdf_parser import extract_pages
from modules.text_embedding import encode_text


def classify_text(text: str, topics: list[str]) -> tuple[str, dict[str, float]]:
    if not topics:
        raise ValueError("topics must not be empty")
    topic_vectors = encode_text(topics)
    text_vector = encode_text([text[:12000]])[0]
    scores = topic_vectors @ text_vector
    result = {topic: float(score) for topic, score in zip(topics, scores)}
    return topics[int(scores.argmax())], result


def classify_pdf(pdf_path: str | Path, topics: list[str]) -> tuple[str, dict[str, float]]:
    pages = extract_pages(pdf_path)
    text = "\n".join(p["text"] for p in pages)
    return classify_text(text, topics)


def organize_pdf(pdf_path: str | Path, topics: list[str], output_dir: str | Path) -> dict:
    pdf_path = Path(pdf_path)
    topic, scores = classify_pdf(pdf_path, topics)
    destination = Path(output_dir) / topic.replace("/", "_")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / pdf_path.name
    if pdf_path.resolve() != target.resolve():
       shutil.copy2(pdf_path, target)
    return {"source": str(pdf_path), "target": str(target), "topic": topic, "scores": scores}
