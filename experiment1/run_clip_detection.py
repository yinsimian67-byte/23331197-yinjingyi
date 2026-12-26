from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import clip
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DEFAULT_DATA_ROOT = "/mnt/datadisk0/yinjingyi/experiment1"
DEFAULT_IMAGE_DIR = "/mnt/datadisk0/yinjingyi/experiment1/images"
DEFAULT_MODEL_PATH = "/mnt/datadisk0/yinjingyi/models/CLIP"
DEFAULT_OUTPUT_DIR = "/mnt/datadisk0/yinjingyi/experiment1/clip_results"
DEFAULT_MODEL_NAME = "ViT-B/32"
DEFAULT_BATCH_SIZE = 64
DEFAULT_TOP_K = 50

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROMPT_TEMPLATES = (
    "a photo of a {}",
    "a photo of the {}",
    "an image of a {}",
    "a clear photo of a {}",
    "a close-up photo of a {}",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR,
                        help="Directory containing the experiment images; searched recursively.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH,
                        help="A local .pt/.pth checkpoint, or a directory containing one.")
    parser.add_argument("--json", default=None,
                        help="Metadata JSON; default: first experiment_1_infos.json under data-root.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser.parse_args()


def find_metadata(data_root: Path, json_arg: str | None) -> Path:
    if json_arg:
        path = Path(json_arg)
        if not path.is_absolute():
            path = data_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Metadata JSON does not exist: {path}")
        return path

    matches = sorted(data_root.rglob("experiment_1_infos.json"))
    if not matches:
        raise FileNotFoundError(
            f"Could not find experiment_1_infos.json below {data_root}. "
            "Use --json /absolute/path/to/experiment_1_infos.json."
        )
    return matches[0]


def resolve_model_path(model_arg: str) -> str:
    """Return a checkpoint path, or a CLIP model alias such as ViT-B/32."""
    path = Path(model_arg)
    if path.is_file():
        return str(path)
    if path.is_dir():
        candidates = [
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".bin", ".jit"}
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No CLIP checkpoint (.pt/.pth/.bin/.jit) found below {path}. "
                "Use --model /path/to/ViT-B-32.pt."
            )
        preferred = [
            p for p in candidates
            if re.search(r"vit[-_]?b[-_]?32|ViT-B-32", p.name, re.IGNORECASE)
        ]
        selected = sorted(preferred or candidates)[0]
        print(f"Using checkpoint: {selected}")
        return str(selected)
    # This also permits using the official alias if the model is not local.
    return model_arg


def load_records(metadata_path: Path) -> List[dict]:
    with metadata_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a non-empty JSON list in {metadata_path}")

    normalized = []
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Record {index} is not a JSON object")
        filename = item.get("filename", item.get("image_name"))
        label = item.get("annotation_cls", item.get("label"))
        if not filename or not label:
            raise ValueError(
                f"Record {index} must contain filename/image_name and "
                "annotation_cls/label"
            )
        normalized.append({"filename": str(filename), "label": str(label)})
    return normalized


def find_images(image_root: Path) -> Dict[str, Path]:
    """Index images by basename; the supplied metadata uses unique basenames."""
    if not image_root.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {image_root}")
    image_map: Dict[str, Path] = {}
    duplicates = []
    for path in image_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        key = path.name
        if key in image_map:
            duplicates.append((key, image_map[key], path))
        else:
            image_map[key] = path
    if duplicates:
        preview = "\n".join(f"  {name}: {a} / {b}" for name, a, b in duplicates[:5])
        raise ValueError("Duplicate image basenames found; cannot map metadata safely:\n" + preview)
    return image_map


def split_synonyms(label: str) -> List[str]:
    # ImageNet-style labels in this dataset use comma-separated synonyms.
    values = [part.strip() for part in label.split(",") if part.strip()]
    return values or [label.strip()]


def make_text_features(model, labels: Sequence[str], device: str) -> torch.Tensor:
    """Encode prompt variants and max-pool variants into one score per class."""
    prompts: List[str] = []
    class_ids: List[int] = []
    for class_id, label in enumerate(labels):
        for synonym in split_synonyms(label):
            for template in PROMPT_TEMPLATES:
                prompts.append(template.format(synonym))
                class_ids.append(class_id)

    text_features = []
    with torch.no_grad():
        for start in range(0, len(prompts), 256):
            tokens = clip.tokenize(prompts[start:start + 256]).to(device)
            features = model.encode_text(tokens).float()
            features /= features.norm(dim=-1, keepdim=True)
            text_features.append(features)
    text_features = torch.cat(text_features, dim=0)

    return text_features, torch.tensor(class_ids, device=device)


class ImageDataset(Dataset):
    def __init__(self, records: Sequence[dict], image_map: Dict[str, Path], preprocess):
        self.items: List[Tuple[dict, Path]] = []
        for record in records:
            filename = Path(record["filename"]).name
            if filename not in image_map:
                raise FileNotFoundError(
                    f"Image listed in metadata was not found below data root: {record['filename']}"
                )
            self.items.append((record, image_map[filename]))
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        record, path = self.items[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                tensor = self.preprocess(image)
        except (UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Could not read image {path}: {exc}") from exc
        return tensor, index


def aggregate_class_scores(
    prompt_scores: torch.Tensor,
    class_ids: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    class_scores = torch.full(
        (prompt_scores.shape[0], num_classes),
        -float("inf"),
        dtype=prompt_scores.dtype,
        device=prompt_scores.device,
    )
    for prompt_id, class_id in enumerate(class_ids.tolist()):
        class_scores[:, class_id] = torch.maximum(
            class_scores[:, class_id], prompt_scores[:, prompt_id]
        )
    return class_scores


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    image_root = Path(args.image_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not data_root.is_dir():
        raise NotADirectoryError(f"Data root does not exist: {data_root}")

    metadata_path = find_metadata(data_root, args.json)
    records = load_records(metadata_path)
    image_map = find_images(image_root)
    print(f"Metadata records: {len(records)}")
    print(f"Images indexed:   {len(image_map)}")

    labels = sorted({record["label"] for record in records})
    label_to_id = {label: i for i, label in enumerate(labels)}
    print(f"Classes:           {len(labels)}")
    if len(records) != len(image_map):
        print("Warning: metadata and image counts differ; only metadata images are processed.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    print(f"Device:            {device}")

    model_arg = resolve_model_path(args.model)
    print(f"Loading CLIP:       {model_arg}")
    model, preprocess = clip.load(model_arg, device=device, jit=False)
    model.eval()

    text_features, class_ids = make_text_features(model, labels, device)
    dataset = ImageDataset(records, image_map, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    all_scores = torch.empty((len(records), len(labels)), dtype=torch.float32)
    with torch.no_grad():
        for images, indices in tqdm(loader, desc="Encoding images"):
            images = images.to(device, non_blocking=(device == "cuda"))
            image_features = model.encode_image(images).float()
            image_features /= image_features.norm(dim=-1, keepdim=True)
            prompt_scores = image_features @ text_features.T
            class_scores = aggregate_class_scores(prompt_scores, class_ids, len(labels))
            all_scores[indices] = class_scores.cpu()

    rows = []
    for index, record in enumerate(records):
        scores = all_scores[index]
        original_id = label_to_id[record["label"]]
        top_values, top_ids = torch.topk(scores, k=min(5, len(labels)))
        predicted_id = int(top_ids[0])
        original_score = float(scores[original_id])
        predicted_score = float(top_values[0])
        other_scores = scores.clone()
        other_scores[original_id] = -float("inf")
        best_other = float(other_scores.max())
        margin = best_other - original_score
        probabilities = torch.softmax(scores * 100.0, dim=0)
        row = {
            "filename": record["filename"],
            "original_label": record["label"],
            "predicted_label": labels[predicted_id],
            "predicted_confidence": f"{float(probabilities[predicted_id]):.6f}",
            "original_score": f"{original_score:.6f}",
            "predicted_score": f"{predicted_score:.6f}",
            "disagreement_margin": f"{margin:.6f}",
            "top5_predictions": " | ".join(
                f"{labels[int(class_id)]}:{float(value):.4f}"
                for value, class_id in zip(top_values, top_ids)
            ),
            "image_path": str(image_map[Path(record["filename"]).name]),
        }
        rows.append(row)

    rows.sort(key=lambda row: float(row["disagreement_margin"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    fields = [
        "rank", "filename", "original_label", "predicted_label",
        "predicted_confidence", "original_score", "predicted_score",
        "disagreement_margin", "top5_predictions", "image_path",
    ]
    write_csv(output_dir / "all_predictions_ranked.csv", rows, fields)
    write_csv(output_dir / f"noisy_labels_top{args.top_k}.csv", rows[:args.top_k], fields)

    submission_rows = [
        {"filename": row["filename"], "true_label": row["predicted_label"]}
        for row in rows[:args.top_k]
    ]
    write_csv(
        output_dir / "noisy_labels_submission.csv",
        submission_rows,
        ["filename", "true_label"],
    )

    with (output_dir / f"noisy_labels_top{args.top_k}.json").open("w", encoding="utf-8") as f:
        json.dump(rows[:args.top_k], f, ensure_ascii=False, indent=2)

    with (output_dir / "noisy_labels_submission.json").open("w", encoding="utf-8") as f:
        json.dump(submission_rows, f, ensure_ascii=False, indent=2)

    print(f"\nResults written to: {output_dir}")
    print(f"Top-{args.top_k} candidates: {output_dir / f'noisy_labels_top{args.top_k}.csv'}")
    print(f"Submission file:     {output_dir / 'noisy_labels_submission.csv'}")
    print("Review the top-50 CSV: predicted_label is the CLIP-estimated true label.")


if __name__ == "__main__":
    main()
