"""
Hypothesis H2: does hybrid retrieval beat dense retrieval?

44 plain-language queries (two per corpus page), written before any scores were looked at.
Run from the repository root:  python -m eval.run_retrieval
"""
import json
from pathlib import Path

import numpy as np

from rag.retriever import get_retriever

HERE = Path(__file__).resolve().parent
K = 3


def main():
    queries = json.loads((HERE / "retrieval_queries.json").read_text(encoding="utf-8"))
    retriever = get_retriever()
    results, rr = {"n_queries": len(queries), "k": K}, {}
    for mode in ("dense", "bm25", "hybrid"):
        ranks = []
        for q in queries:
            pages = [(e.source, e.page) for e in retriever.retrieve(q["query"], k=K, mode=mode)]
            target = (q["target_source"], q["target_page"])
            ranks.append(pages.index(target) + 1 if target in pages else 0)
        ranks = np.array(ranks)
        rr[mode] = np.array([1.0 / r if r else 0.0 for r in ranks])
        results[mode] = {"hit@1": round(float((ranks == 1).mean()), 3),
                         f"hit@{K}": round(float((ranks > 0).mean()), 3),
                         f"mrr@{K}": round(float(rr[mode].mean()), 3)}
        print(f"{mode:7s} {results[mode]}")

    # Paired bootstrap over queries: an interval containing 0 means no clear difference
    rng = np.random.default_rng(0)
    for base in ("dense", "bm25"):
        diff = rr["hybrid"] - rr[base]
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        low, high = (round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5]))
        results[f"hybrid_minus_{base}_mrr_95ci"] = [low, high]
        print(f"hybrid - {base}: MRR difference {diff.mean():+.3f}, 95% CI [{low}, {high}]")

    out = HERE / "results" / "retrieval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
