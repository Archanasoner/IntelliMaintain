"""
Person 2 Deliverable: Retrieval Benchmark Evaluation
-----------------------------------------------------
Evaluates Hypothesis H2:
"Hybrid retrieval plus reranking improves retrieval quality over basic dense retrieval"
Metrics computed:
- Hit@1, Hit@3 (Recall at k)
- MRR (Mean Reciprocal Rank)
"""
import numpy as np
from rag.retriever import get_retriever

# Labeled query-relevance test benchmark (Ground truth target source & page)
BENCHMARK_QUERIES = [
    {
        "query": "outer race spalling BPFO inspection and lubrication check",
        "target_source": "ISO_15243_rolling_bearings_damage.pdf",
        "target_page": 45
    },
    {
        "query": "outer race defect characteristic frequency 9 balls 1797 RPM",
        "target_source": "SKF_bearing_fault_analysis_guide.pdf",
        "target_page": 8
    },
    {
        "query": "inner race defect BPFI 1X shaft sidebands load zone modulation",
        "target_source": "SKF_bearing_fault_analysis_guide.pdf",
        "target_page": 18
    },
    {
        "query": "inner ring damage disassembly shaft journal m5 tolerance",
        "target_source": "ISO_15243_rolling_bearings_damage.pdf",
        "target_page": 46
    },
    {
        "query": "ball element defect BSF spin frequency cage breakdown seizure",
        "target_source": "SKF_bearing_fault_analysis_guide.pdf",
        "target_page": 24
    },
    {
        "query": "ISO 10816 vibration velocity zones zone C warning zone D shutdown",
        "target_source": "General_Condition_Monitoring_Std_ISO10816.pdf",
        "target_page": 4
    },
    {
        "query": "VFD electrical fluting washboard ridges shaft grounding",
        "target_source": "NSK_bearing_maintenance_handbook.pdf",
        "target_page": 36
    },
    {
        "query": "motor M-04 incident outer race spall silica grease contamination",
        "target_source": "Historical_Plant_Maintenance_Logs.pdf",
        "target_page": 3
    },
    {
        "query": "normal healthy bearing baseline purring acoustic monitoring",
        "target_source": "NSK_bearing_maintenance_handbook.pdf",
        "target_page": 15
    },
    {
        "query": "proper bearing installation induction heating 110 degrees C",
        "target_source": "SKF_bearing_fault_analysis_guide.pdf",
        "target_page": 38
    }
]


def evaluate_retrieval(mode: str = "hybrid", k: int = 3):
    retriever = get_retriever()
    hit_1 = 0
    hit_k = 0
    rr_scores = []

    for item in BENCHMARK_QUERIES:
        q = item["query"]
        target_src = item["target_source"].lower()
        target_pg = item["target_page"]

        results = retriever.retrieve(query=q, k=k, mode=mode)

        reciprocal_rank = 0.0
        for rank, res in enumerate(results, 1):
            # Check if retrieved chunk matches target source and page
            if target_src in res.source.lower() and res.page == target_pg:
                if rank == 1:
                    hit_1 += 1
                hit_k += 1
                reciprocal_rank = 1.0 / rank
                break

        rr_scores.append(reciprocal_rank)

    n = len(BENCHMARK_QUERIES)
    return {
        "mode": mode,
        "hit@1": round(hit_1 / n, 4),
        f"hit@{k}": round(hit_k / n, 4),
        "mrr": round(float(np.mean(rr_scores)), 4)
    }


if __name__ == "__main__":
    print("=" * 60)
    print("PERSON 2: RAG RETRIEVAL BENCHMARK EVALUATION (Hypothesis H2)")
    print("=" * 60)

    for mode in ["dense", "bm25", "hybrid"]:
        res = evaluate_retrieval(mode=mode, k=3)
        print(f"Mode: {mode.upper():8s} | Hit@1: {res['hit@1']:.2%} | Hit@3: {res['hit@3']:.2%} | MRR: {res['mrr']:.4f}")

    print("=" * 60)
