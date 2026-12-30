"""
Hypothesis H2: does hybrid retrieval beat dense retrieval?

    python -m eval.run_retrieval                      # the published manuals in data/manuals
    python -m eval.run_retrieval --corpus synthetic   # development set, not for reporting
    python -m eval.run_retrieval --bge                # also test BGE embeddings (downloads the model)

The queries were written, and their correct pages labelled, before any scores were looked at.
For the manuals, unlabelled pages found by any method were then reviewed without showing which
method found them, and added where they answer the question. A query can have several correct
pages. Index pages that only point to another page do not count.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rag.retriever import MaintenanceRetriever

HERE = Path(__file__).resolve().parent
K = 3


def load_queries(corpus):
    if corpus == "manuals":
        items = json.loads((HERE / "retrieval_queries_manuals.json").read_text(encoding="utf-8"))
        return [(q["query"], {(f, p) for f, pages in q["relevant"].items() for p in pages}) for q in items]
    items = json.loads((HERE.parent / "tests" / "fixtures" / "synthetic_queries.json").read_text(encoding="utf-8"))
    return [(q["query"], {(q["target_source"], q["target_page"])}) for q in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["manuals", "synthetic"], default="manuals")
    ap.add_argument("--bge", action="store_true")
    args = ap.parse_args()
    corpus = args.corpus
    modes = ["dense", "bm25", "hybrid"] + (["embed", "hybrid_embed"] if args.bge else [])
    queries = load_queries(corpus)
    retriever = MaintenanceRetriever(corpus=corpus)
    sources = sorted({c["source"] for c in retriever.chunks})
    missing = {f for _, relevant in queries for f, _ in relevant} - set(sources)
    if missing:
        raise SystemExit(f"These labelled documents are not loaded: {sorted(missing)}. Run: python -m rag.download_manuals")
    results, rr = {"corpus": corpus, "documents": sources, "n_queries": len(queries), "k": K}, {}
    for mode in modes:
        ranks = []
        for query, relevant in queries:
            pages = [(e.source, e.page) for e in retriever.retrieve(query, k=K, mode=mode)]
            ranks.append(next((n for n, page in enumerate(pages, 1) if page in relevant), 0))
        ranks = np.array(ranks)
        rr[mode] = np.array([1.0 / r if r else 0.0 for r in ranks])
        results[mode] = {"hit@1": round(float((ranks == 1).mean()), 3),
                         f"hit@{K}": round(float((ranks > 0).mean()), 3),
                         f"mrr@{K}": round(float(rr[mode].mean()), 3)}
        print(f"{mode:12s} {results[mode]}")

    # Paired bootstrap over queries: an interval containing 0 means no clear difference
    rng = np.random.default_rng(0)
    pairs = [("hybrid", "dense"), ("hybrid", "bm25")]
    if args.bge:
        pairs += [("embed", "dense"), ("hybrid_embed", "embed"), ("hybrid_embed", "hybrid")]
    for new, base in pairs:
        diff = rr[new] - rr[base]
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        low, high = (round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5]))
        results[f"{new}_minus_{base}_mrr_95ci"] = [low, high]
        print(f"{new} - {base}: MRR difference {diff.mean():+.3f}, 95% CI [{low}, {high}]")

    if corpus == "synthetic":
        return  # development set only, nothing to report
    out = HERE / "results" / f"retrieval_{corpus}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
