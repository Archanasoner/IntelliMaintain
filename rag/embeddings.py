"""
Semantic search with BGE sentence embeddings (from Kavin's p2-rag branch).

BGE compares meaning, so it can match "ring turning on the shaft" with "creep". The model is
downloaded once (about 130 MB) from Hugging Face. Passage vectors are cached in
data/manuals/.cache and rebuilt when the passages change.
"""
import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# The BGE authors recommend this prefix for short questions; passages get no prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def encode(texts: List[str]) -> np.ndarray:
    """Returns one unit-length vector per text, so a dot product is the cosine similarity."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return np.asarray(_model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def passage_vectors(texts: List[str], cache_dir: Path) -> np.ndarray:
    key = hashlib.sha256(json.dumps([MODEL_NAME, texts]).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"bge_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = encode(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def query_vector(query: str) -> np.ndarray:
    return encode([QUERY_PREFIX + query])[0]
