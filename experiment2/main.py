import argparse
import json
from pathlib import Path
from modules.paper_search import index_papers, search_papers
from modules.image_search import index_images, search_images
from modules.paper_classifier import organize_pdf
from config import PAPER_DIR, IMAGE_DIR, OUTPUT_DIR


def parse_topics(value: str) -> list[str]:
    topics = [x.strip() for x in value.split(",") if x.strip()]
    if not topics:
        raise argparse.ArgumentTypeError("topics cannot be empty")
    return topics


def main():
    parser = argparse.ArgumentParser(description="Local Multimodal AI Agent")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index_papers"); p.add_argument("directory", nargs="?", default=str(PAPER_DIR))
    p = sub.add_parser("index_images"); p.add_argument("directory", nargs="?", default=str(IMAGE_DIR))
    p = sub.add_parser("search_paper"); p.add_argument("query"); p.add_argument("--top-k", type=int, default=5)
    p = sub.add_parser("search_image"); p.add_argument("query"); p.add_argument("--top-k", type=int, default=5)
    p = sub.add_parser("organize_papers"); p.add_argument("directory"); p.add_argument("--topics", required=True, type=parse_topics); p.add_argument("--output", default=str(OUTPUT_DIR / "organized_papers"))
    p = sub.add_parser("add_paper"); p.add_argument("path"); p.add_argument("--topics", required=True, type=parse_topics); p.add_argument("--output", default=str(OUTPUT_DIR / "organized_papers"))
    args = parser.parse_args()
    if args.command == "index_papers": print(json.dumps({"chunks": index_papers(args.directory)}, ensure_ascii=False))
    elif args.command == "index_images": print(json.dumps({"images": index_images(args.directory)}, ensure_ascii=False))
    elif args.command == "search_paper": print(json.dumps(search_papers(args.query, args.top_k), ensure_ascii=False, indent=2))
    elif args.command == "search_image": print(json.dumps(search_images(args.query, args.top_k), ensure_ascii=False, indent=2))
    elif args.command == "add_paper": print(json.dumps(organize_pdf(args.path, args.topics, args.output), ensure_ascii=False, indent=2))
    elif args.command == "organize_papers":
        source = Path(args.directory).resolve()
        destination = Path(args.output).resolve()
        results = [organize_pdf(p, args.topics, destination) for p in source.rglob("*.pdf") if destination not in p.resolve().parents]
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
