"""
Shows what the app will cite from the downloaded manuals, so the citations can be checked by eye.

Run from the repository root:  python -m rag.check_manuals
"""
import logging
from collections import Counter

from agent.orchestrator import FAULT_QUERY, extract_grounded_actions, healthy_advice, retrieval_query, retrieve_for_advice
from rag.retriever import MaintenanceRetriever

logging.getLogger("pypdf").setLevel(logging.ERROR)


def main():
    retriever = MaintenanceRetriever(corpus="manuals")
    print("Searchable passages:")
    for source, n in Counter(c["source"] for c in retriever.chunks).items():
        print(f"  {n:4d}  {source}")
    for fault in FAULT_QUERY:
        evidence = retrieve_for_advice(retrieval_query(fault), "hybrid", prefer_advice=fault != "normal")
        print(f"\n=== {fault} ===")
        for e in evidence:
            print(f"  {e.source} p.{e.page}: {' '.join(e.text.split())[:110]}...")
        actions = [healthy_advice(evidence)] if fault == "normal" else extract_grounded_actions(evidence)
        for i, action in enumerate(actions, 1):
            print(f"  {i}. {action}")


if __name__ == "__main__":
    main()
