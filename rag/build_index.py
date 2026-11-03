"""
Builds FAISS vector index and BM25 index from data/corpus/ using BGE embedding model.
Saves index and metadata to rag/index/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from rag.parse_and_chunk import build_corpus_chunks

INDEX_DIR = Path(__file__).resolve().parent / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def build_and_save_index():
    print(f"Loading chunks from PDF corpus...")
    chunks = build_corpus_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print(f"Encoding {len(texts)} chunks with BGE...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    print(f"Building FAISS IndexFlatIP (cosine similarity) with dim={dim}...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"Total vectors in FAISS index: {index.ntotal}")

    # Build BM25 index for hybrid retrieval support
    tokenized_corpus = [doc.lower().split() for doc in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    # Save artifacts
    index_file = INDEX_DIR / "faiss_index.bin"
    meta_file = INDEX_DIR / "chunks_meta.pkl"
    bm25_file = INDEX_DIR / "bm25.pkl"

    faiss.write_index(index, str(index_file))
    with open(meta_file, "wb") as f:
        pickle.dump(chunks, f)
    with open(bm25_file, "wb") as f:
        pickle.dump(bm25, f)

    print(f"Successfully saved index to {index_file}")
    print(f"Successfully saved metadata to {meta_file}")
    print(f"Successfully saved BM25 to {bm25_file}")


if __name__ == "__main__":
    build_and_save_index()
