"""
Person 2 Deliverable: RAG Hybrid Retrieval Pipeline
----------------------------------------------------
Reads the published manuals in data/manuals/ (see rag/download_manuals.py). The synthetic texts in
tests/fixtures are used only by the tests and as a development set, never as a fallback. Provides:
- dense:        TF-IDF word vectors, cosine similarity
- bm25:         BM25 keyword scores
- hybrid:       weighted sum of dense and bm25, plus small keyword boosts
- embed:        BGE sentence embeddings, cosine similarity (rag/embeddings.py)
- hybrid_embed: reciprocal rank fusion of embed and bm25

Set IM_RAG_BACKEND=bge to make the app use embed for "dense" and hybrid_embed for "hybrid".
"""
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from rank_bm25 import BM25Okapi

from schemas import EvidenceChunk

CORPUS_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "synthetic_corpus"
MANUALS_DIR = Path(__file__).resolve().parent.parent / "data" / "manuals"
CHUNK_WORDS = 220
MIN_SECTION_WORDS = 60
MIN_CHUNK_WORDS = 40
CACHE_VERSION = 3
RRF_K = 60  # standard constant for reciprocal rank fusion
BGE_MODES = {"dense": "embed", "hybrid": "hybrid_embed"}
_STEMMER = snowballstemmer.stemmer("english")


def split_page(text: str) -> List[str]:
    """Splits one PDF page into passages, dropping contents lists and near-empty pages."""
    # Rejoin words split across lines; \u00ad is an invisible hyphen
    text = re.sub("\u00ad\\s*", "", text)
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.split("\n")]
    # Some PDFs put a space before punctuation
    lines = [re.sub(r" ([.,;:])(?=\s|$|\w\s?\.)", r"\1", l) for l in lines]
    # Contents entries look like "Lubrication . . . . 12"
    lines = [l for l in lines if l and not re.search(r"(?:\.\s*){4,}", l)]
    passages, current, count = [], [], 0
    for line in lines:
        # Keep each numbered entry ("38 Rolling surfaces are spalled ...") in one passage
        if count >= MIN_SECTION_WORDS and re.match(r"\d+(\.\d+)* [A-Z][a-z]+ \w+", line):
            passages.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += len(line.split())
        if count >= CHUNK_WORDS:
            passages.append("\n".join(current))
            current, count = [], 0
    if current:
        if passages and count < MIN_CHUNK_WORDS:
            passages[-1] += "\n" + "\n".join(current)
        else:
            passages.append("\n".join(current))
    return [p for p in passages if sum(w.isalpha() for w in p.split()) >= MIN_CHUNK_WORDS // 2]


def load_manual(path: Path) -> List[Dict[str, Any]]:
    """Returns the passages of one PDF. Pages are PDF page numbers, not the printed ones."""
    stat = path.stat()
    key = [CACHE_VERSION, stat.st_size, int(stat.st_mtime)]
    cache = path.parent / ".cache" / f"{path.stem}.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["key"] == key:
            return saved["passages"]
    import logging
    from pypdf import PdfReader
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    passages = [{"page": n, "text": t}
                for n, page in enumerate(PdfReader(path).pages, 1)
                for t in split_page(page.extract_text() or "")]
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"key": key, "passages": passages}), encoding="utf-8")
    return passages


class MaintenanceRetriever:
    def __init__(self, corpus: Optional[str] = None, corpus_dir: Path = CORPUS_DIR, manuals_dir: Path = MANUALS_DIR):
        """corpus: "manuals" (default) or "synthetic" (tests only)."""
        corpus = corpus or os.getenv("IM_CORPUS", "manuals")
        self.corpus_dir = corpus_dir
        self.chunks: List[Dict[str, Any]] = []
        self._vectors: Optional[np.ndarray] = None  # BGE vectors, computed on first use
        if corpus != "synthetic":
            self._load_manuals(manuals_dir)
        self.corpus = "manuals" if self.chunks else "synthetic"
        if not self.chunks:
            if corpus != "synthetic":
                raise FileNotFoundError(f"No readable PDFs in {manuals_dir}. Run: python -m rag.download_manuals")
            self._load_and_chunk_corpus()

        # Build Sparse BM25 Index
        tokenized_corpus = [self._tokenize(c["text"] + " " + c["section"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Build Dense Vector Space
        self.vectorizer = TfidfVectorizer(
            analyzer=self._words_and_pairs,
            max_features=5000,
            sublinear_tf=True
        )
        texts = [c["text"] + " " + c["section"] for c in self.chunks]
        self.dense_matrix = self.vectorizer.fit_transform(texts)

    def _tokenize(self, text: str) -> List[str]:
        """Lower-case word stems without stop words, so "spalled" matches "spalling"."""
        words = [w for w in re.findall(r"\b\w+\b", text.lower()) if w not in ENGLISH_STOP_WORDS]
        return _STEMMER.stemWords(words)

    def _words_and_pairs(self, text: str) -> List[str]:
        words = self._tokenize(text)
        return words + [f"{a} {b}" for a, b in zip(words, words[1:])]

    def _embedding_scores(self, query: str) -> np.ndarray:
        from rag.embeddings import passage_vectors, query_vector
        if self._vectors is None:
            self._vectors = passage_vectors([c["text"] for c in self.chunks], MANUALS_DIR / ".cache")
        return self._vectors @ query_vector(query)

    def _top(self, scores: np.ndarray, k: int) -> List[EvidenceChunk]:
        return [EvidenceChunk(text=self._display(self.chunks[i]), source=self.chunks[i]["source"],
                              page=self.chunks[i]["page"], score=round(float(scores[i]), 3))
                for i in np.argsort(-scores, kind="stable")[:k]]

    def _load_manuals(self, manuals_dir: Path):
        for path in sorted(manuals_dir.glob("*.pdf")):
            try:
                passages = load_manual(path)
            except Exception as e:
                print(f"[RAG Warning] Could not read {path.name}: {e}")
                continue
            if not passages:
                print(f"[RAG Warning] {path.name} has no readable text (scanned images?), so it is not searchable.")
            for p in passages:
                self.chunks.append({"id": len(self.chunks), "source": path.name, "page": p["page"],
                                    "section": "", "text": p["text"]})

    @staticmethod
    def _display(c: Dict[str, Any]) -> str:
        return f"[{c['section']}] {c['text']}" if c["section"] else c["text"]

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
        'dense' (C1 / C4), 'bm25', 'hybrid' (C2 / C5), 'embed' or 'hybrid_embed'; see the top of this file.
        """
        if not self.chunks:
            return []

        # 1. Sparse BM25 Scoring
        tokenized_q = self._tokenize(query)
        bm25_raw = np.array(self.bm25.get_scores(tokenized_q), dtype=float)
        max_bm25 = np.max(bm25_raw) if np.max(bm25_raw) > 0 else 1.0
        bm25_norm = bm25_raw / max_bm25

        if mode in ("embed", "hybrid_embed"):
            similarity = self._embedding_scores(query)
            if mode == "embed":
                return self._top(similarity, k)
            fused = sum(1.0 / (RRF_K + 1 + np.argsort(np.argsort(-s, kind="stable"), kind="stable"))
                        for s in (similarity, bm25_raw))
            return self._top(fused / fused.max(), k)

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
                    text=self._display(c),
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
                    text=self._display(c),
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
                text=self._display(c),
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
    if os.getenv("IM_RAG_BACKEND", "tfidf").lower() == "bge":
        mode = BGE_MODES.get(mode, mode)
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
