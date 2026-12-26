from functools import lru_cache
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from config import IMAGE_MODEL


@lru_cache(maxsize=1)
def get_model_and_processor():
    return CLIPModel.from_pretrained(IMAGE_MODEL), CLIPProcessor.from_pretrained(IMAGE_MODEL)


def encode_images(paths: list[str | Path]):
    model, processor = get_model_and_processor()
    images = [Image.open(path).convert("RGB") for path in paths]
    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        vectors = model.get_image_features(**inputs)
    return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def encode_queries(queries: list[str]):
    model, processor = get_model_and_processor()
    inputs = processor(text=queries, return_tensors="pt", padding=True)
    with torch.no_grad():
        vectors = model.get_text_features(**inputs)
    return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
