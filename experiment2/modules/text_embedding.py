from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config import TEXT_MODEL


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(TEXT_MODEL)


def encode_text(texts: list[str], normalize: bool = True):
    return get_model().encode(texts, normalize_embeddings=normalize, show_progress_bar=False)
