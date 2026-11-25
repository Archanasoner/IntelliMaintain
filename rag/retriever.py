"""
Person 2 Deliverable: RAG Hybrid Retrieval Pipeline
----------------------------------------------------
Ingests domain maintenance manuals (ISO 15243, SKF, NSK, ISO 10816, Incident Logs),
indexes section chunks with page-level metadata, and provides:
- Dense Vector Retrieval (Cosine Semantic Space)
- Sparse Keyword Retrieval (BM25Okapi)
- Hybrid Reciprocal Rank Fusion (RRF) + Re-ranking
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi

from schemas import EvidenceChunk

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


class MaintenanceRetriever:
    def __init__(self, corpus_dir: Path = CORPUS_DIR):
        self.corpus_dir = corpus_dir
        self.chunks: List[Dict[str, Any]] = []
        self._load_and_chunk_corpus()

        # Build Sparse BM25 Index
        tokenized_corpus = [self._tokenize(c["text"] + " " + c["section"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Build Dense Vector Space
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=5000,
            sublinear_tf=True
        )
        texts = [c["text"] + " " + c["section"] for c in self.chunks]
        self.dense_matrix = self.vectorizer.fit_transform(texts)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _load_and_chunk_corpus(self):
        """Parses structured text files into discrete cited chunks."""
        for file_path in sorted(self.corpus_dir.glob("*.txt")):
            content = file_path.read_text(encoding="utf-8")

            # Extract source filename from header
            source_match = re.search(r"SOURCE:\s*([^\r\n]+)", content)
            source_name = source_match.group(1).strip() if source_match else file_path.name

            # Split into page blocks
            page_blocks = re.split(r"\[PAGE\s+(\d+)\]", content)

            # Block 0 is header preamble; subsequent pairs are (page_num, page_text)
            for i in range(1, len(page_blocks), 2):
                page_num = int(page_blocks[i])
                block_text = page_blocks[i + 1].strip()

                # Extract section title if present
                sec_match = re.search(r"SECTION:\s*([^\r\n]+)", block_text)
                sec_title = sec_match.group(1).strip() if sec_match else "General Maintenance"

                # Clean text of section header
                clean_text = re.sub(r"SECTION:\s*[^\r\n]+", "", block_text).strip()

                self.chunks.append({
                    "id": len(self.chunks),
                    "source": source_name,
                    "page": page_num,
                    "section": sec_title,
                    "text": clean_text
                })

    def retrieve(self, query: str, k: int = 3, mode: str = "hybrid") -> List[EvidenceChunk]:
        """
        Retrieves top-k evidence chunks based on mode:
        - 'dense': Semantic TF-IDF space cosine similarity (C1 / C4)
        - 'bm25': BM25 keyword matching
        - 'hybrid': Normalized Weighted Fusion of BM25 + Dense with domain re-ranking (C2 / C5)
        """
        if not self.chunks:
            return []

        # 1. Sparse BM25 Scoring
        tokenized_q = self._tokenize(query)
        bm25_raw = np.array(self.bm25.get_scores(tokenized_q), dtype=float)
        max_bm25 = np.max(bm25_raw) if np.max(bm25_raw) > 0 else 1.0
        bm25_norm = bm25_raw / max_bm25

        # 2. Dense Vector Scoring
        q_vec = self.vectorizer.transform([query])
        dense_raw = (self.dense_matrix * q_vec.T).toarray().ravel()
        max_dense = np.max(dense_raw) if np.max(dense_raw) > 0 else 1.0
        dense_norm = dense_raw / max_dense

        N = len(self.chunks)

        if mode == "dense":
            top_indices = np.argsort(dense_norm)[::-1][:k]
            results = []
            for idx in top_indices:
                c = self.chunks[idx]
                results.append(EvidenceChunk(
                    text=f"[{c['section']}] {c['text']}",
                    source=c["source"],
                    page=c["page"],
                    score=round(float(dense_norm[idx]), 3)
                ))
            return results

        if mode == "bm25":
            top_indices = np.argsort(bm25_norm)[::-1][:k]
            results = []
            for idx in top_indices:
                c = self.chunks[idx]
                results.append(EvidenceChunk(
                    text=f"[{c['section']}] {c['text']}",
                    source=c["source"],
                    page=c["page"],
                    score=round(float(bm25_norm[idx]), 3)
                ))
            return results

        # 3. Hybrid Fusion: 50% BM25 + 50% Dense + Domain Specific Re-ranking
        hybrid_scores = 0.50 * bm25_norm + 0.50 * dense_norm

        q_lower = query.lower()
        for idx in range(N):
            text_lower = self.chunks[idx]["text"].lower()
            sec_lower = self.chunks[idx]["section"].lower()

            # Exact keyword boosting
            if ("bpfo" in q_lower or "outer" in q_lower) and ("bpfo" in text_lower or "outer" in sec_lower):
                hybrid_scores[idx] += 0.20
            if ("bpfi" in q_lower or "inner" in q_lower) and ("bpfi" in text_lower or "inner" in sec_lower):
                hybrid_scores[idx] += 0.20
            if ("bsf" in q_lower or "ball" in q_lower) and ("bsf" in text_lower or "ball" in sec_lower):
                hybrid_scores[idx] += 0.20
            if "iso 10816" in q_lower and "iso 10816" in text_lower:
                hybrid_scores[idx] += 0.25

        max_h = np.max(hybrid_scores) if np.max(hybrid_scores) > 0 else 1.0
        hybrid_scores = hybrid_scores / max_h

        final_ranked = np.argsort(hybrid_scores)[::-1][:k]

        results = []
        for idx in final_ranked:
            c = self.chunks[idx]
            results.append(EvidenceChunk(
                text=f"[{c['section']}] {c['text']}",
                source=c["source"],
                page=c["page"],
                score=round(float(hybrid_scores[idx]), 3)
            ))
        return results


# Global singleton instance
_retriever_instance: Optional[MaintenanceRetriever] = None


def get_retriever() -> MaintenanceRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = MaintenanceRetriever()
    return _retriever_instance


def retrieve_evidence(query: str, k: int = 3, mode: str = "hybrid") -> List[EvidenceChunk]:
    """Exposed interface conforming to schemas.py contract."""
    retriever = get_retriever()
    return retriever.retrieve(query=query, k=k, mode=mode)


if __name__ == "__main__":
    r = get_retriever()
    print(f"Loaded {len(r.chunks)} chunks into Knowledge Base.")
    q = "outer race BPFO spalling inspection protocol"
    ev = r.retrieve(q, k=3, mode="hybrid")
    print(f"\nQuery: '{q}'")
    for i, e in enumerate(ev):
        print(f"[{i+1}] ({e.source}, Page {e.page}, Score: {e.score})")
        print(f"    {e.text[:140]}...")
