"""
Retrieval engine for IntelliMaintain.
Searches the BGE FAISS index and returns a list of EvidenceChunk (see schemas.py)
with exact document name, page number, similarity score, and text excerpt.
"""
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from schemas import EvidenceChunk

INDEX_DIR = Path(__file__).resolve().parent / "index"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

_model = None
_index = None
_chunks_meta = None


def _load_resources():
    global _model, _index, _chunks_meta
    if _index is None or _chunks_meta is None:
        index_file = INDEX_DIR / "faiss_index.bin"
        meta_file = INDEX_DIR / "chunks_meta.pkl"

        if not index_file.exists() or not meta_file.exists():
            raise FileNotFoundError(
                f"Index files not found in {INDEX_DIR}. Run `python rag/build_index.py` first."
            )

        _index = faiss.read_index(str(index_file))
        with open(meta_file, "rb") as f:
            _chunks_meta = pickle.load(f)

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)


def retrieve_evidence(query: str, top_k: int = 4) -> List[EvidenceChunk]:
    """
    Retrieves the top_k most relevant evidence passages for a query.
    Returns: List[EvidenceChunk] with text, source, page, and cosine similarity score.
    """
    _load_resources()

    # BGE models benefit from normalized queries for inner product (cosine similarity)
    query_vec = _model.encode([query], normalize_embeddings=True)
    query_vec = np.ascontiguousarray(query_vec, dtype=np.float32)

    scores, indices = _index.search(query_vec, top_k)

    results: List[EvidenceChunk] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or idx >= len(_chunks_meta):
            continue
        item = _chunks_meta[idx]
        results.append(
            EvidenceChunk(
                text=item["text"],
                source=item["source"],
                page=int(item["page"]),
                score=round(float(score), 4),
            )
        )

    return results


if __name__ == "__main__":
    test_query = "outer race fault high kurtosis inspection action"
    print(f"Executing mandatory P2 test query:")
    print(f"Query: '{test_query}'\n" + "-" * 70)

    evidence_list = retrieve_evidence(test_query, top_k=4)

    for i, ev in enumerate(evidence_list, 1):
        print(f"\n[Result {i}] Score: {ev.score:.4f}")
        print(f"Source: {ev.source} | Page: {ev.page}")
        print(f"Excerpt: {ev.text[:280]}...")
