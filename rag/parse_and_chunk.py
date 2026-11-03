"""
PDF parsing and chunking for IntelliMaintain RAG.
Extracts page-by-page text from data/corpus/ and chunks text (500-800 tokens with overlap)
while preserving exact source document name and 1-indexed page number.
"""
from pathlib import Path
from typing import List, Dict, Any
import pypdf

CORPUS_DIR = Path("data/corpus")


def extract_pages_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extracts text page by page from a single PDF."""
    reader = pypdf.PdfReader(str(pdf_path))
    pages_data = []
    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        clean_text = " ".join(text.split())
        if clean_text:
            pages_data.append({
                "source": pdf_path.name,
                "page": page_idx + 1,  # 1-indexed
                "text": clean_text
            })
    return pages_data


def chunk_text(text: str, chunk_size_words: int = 250, overlap_words: int = 50) -> List[str]:
    """
    Splits text into chunks of roughly 500-800 tokens (approx 200-350 words)
    with overlap. If the text is shorter than chunk_size, returns the text as a single chunk.
    """
    words = text.split()
    if len(words) <= chunk_size_words:
        return [text]

    chunks = []
    step = chunk_size_words - overlap_words
    for i in range(0, len(words), step):
        chunk_words = words[i: i + chunk_size_words]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        if i + chunk_size_words >= len(words):
            break
    return chunks


def build_corpus_chunks(corpus_dir: Path = CORPUS_DIR) -> List[Dict[str, Any]]:
    """Parses all PDFs in corpus_dir and generates chunks with source and page metadata."""
    pdf_files = sorted(corpus_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {corpus_dir}")

    all_chunks = []
    chunk_counter = 0

    for pdf_path in pdf_files:
        pages = extract_pages_from_pdf(pdf_path)
        for p in pages:
            text_chunks = chunk_text(p["text"], chunk_size_words=200, overlap_words=40)
            for c in text_chunks:
                chunk_counter += 1
                all_chunks.append({
                    "chunk_id": f"{p['source']}_p{p['page']}_c{chunk_counter}",
                    "source": p["source"],
                    "page": p["page"],
                    "text": c
                })

    return all_chunks


if __name__ == "__main__":
    chunks = build_corpus_chunks()
    print(f"Total chunks extracted: {len(chunks)} from {len(list(CORPUS_DIR.glob('*.pdf')))} PDFs")
    if chunks:
        sample = chunks[0]
        print("\nSample chunk:")
        print(f"  Source: {sample['source']}")
        print(f"  Page: {sample['page']}")
        print(f"  Text preview: {sample['text'][:150]}...")
