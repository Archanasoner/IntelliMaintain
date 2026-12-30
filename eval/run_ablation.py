"""
C0-C5 ablation: which fault does each configuration name, and what happens when the
classifier is wrong (hypothesis H4)?

Run from the repository root:
    python -m eval.run_ablation                    # original CWRU recordings in data/raw
    python -m eval.run_ablation --data simulated   # quick pipeline check, not a result

The Random Forest is trained on loads 0-2 HP here and tested on load 3 HP only.

This measures the local rule-based engine (fast_mode). It says nothing about LLM answer
quality. C0-C2 have no classifier, so they can never name a fault.
"""
import argparse
import json
from pathlib import Path
from unittest import mock

import numpy as np

import agent.orchestrator as orchestrator
import agent.tools as tools
from agent.orchestrator import run_agent
from ml.edge_detector import process_edge_window
from ml.load_data import RAW_DIR, TRAIN_FS_HZ, load_signal, parse_name, window_signal
from ml.stream_feeder import load_vibration_series
from schemas import ClassifyResult

CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C5"]
CLASSES = ["normal", "inner_race", "outer_race", "ball"]
LOAD_RPM = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}
SEGMENT_SEC = 0.2
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
QUESTION = "Diagnose the bearing condition and recommend maintenance."


def segments(x, fs):
    n = max(2048, int(SEGMENT_SEC * fs))
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n)]


def sample_cases():
    cases = []
    for label, name in [("outer_race", "simulated_outer_race.csv"), ("inner_race", "simulated_inner_race.csv"),
                        ("normal", "simulated_normal.csv")]:
        x, fs = load_vibration_series(FIXTURES / name)
        cases += [(label, name, s, fs, 1797.0) for s in segments(x, fs)]
    return cases


def cwru_cases(raw_dir, max_segments):
    """Returns (held-out load 3 cases, model trained on loads 0-2)."""
    from sklearn.ensemble import RandomForestClassifier
    from ml.features import FEATURE_NAMES, extract_features
    import pandas as pd

    frames, labels, cases, seen_loads = [], [], [], set()
    for path in sorted(Path(raw_dir).rglob("*.mat")):
        label, _, load, file_no = parse_name(path)
        x = load_signal(path, file_no)
        seen_loads.add(load)
        if load == 3:
            cases += [(label, path.name, s, TRAIN_FS_HZ, LOAD_RPM[3])
                      for s in segments(x, TRAIN_FS_HZ)[:max_segments]]
        else:
            f = extract_features(window_signal(x))
            frames.append(f)
            labels += [label] * len(f)
    if not cases or not frames:
        raise SystemExit(f"Need CWRU 48 kHz .mat files for loads 0-2 and load 3 in {raw_dir}; "
                         f"found loads {sorted(seen_loads)}. Run: python -m ml.download_cwru")
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(pd.concat(frames)[FEATURE_NAMES], labels)
    model.n_jobs = 1  # faster for one small segment at a time
    return cases, model


def summarise(rows):
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r["predicted"] == r["true"])
    return {
        "segments": len(rows),
        "recordings": len(by_file),
        "named_a_condition": round(float(np.mean([r["predicted"] is not None for r in rows])), 3),
        "accuracy": round(float(np.mean([r["predicted"] == r["true"] for r in rows])), 3),
        # Segments of one recording are not independent, so also average per recording
        "accuracy_per_recording": round(float(np.mean([np.mean(v) for v in by_file.values()])), 3),
    }


def evaluate(cases):
    results = {}
    for cfg in CONFIGS:
        rows, cited, actions = [], 0, 0
        for label, name, x, fs, rpm in cases:
            res = run_agent(QUESTION, process_edge_window(x, fs=fs).features, rpm=rpm, config=cfg, signal=x, fs=fs)
            rows.append({"file": name, "true": label, "predicted": res.trace.fault_class})
            retrieved = [f"[{e.source}, p.{e.page}]" for e in res.diagnosis.document_evidence]
            for line in filter(None, res.diagnosis.recommended_actions.split("\n")):
                actions += 1
                cited += any(c in line for c in retrieved)
        results[cfg] = {**summarise(rows), "actions_citing_retrieved_page": round(cited / actions, 3)}
        print(cfg, results[cfg])
    return results


def run_forced(label, feats, x, fs, rpm, cfg):
    """Runs the agent with the classifier forced to say `label`. Returns (final fault, was a conflict raised)."""
    forced = ClassifyResult(fault_class=label, confidence=0.89, anomaly_score=0.6, top_features=["kurtosis"])
    with mock.patch.object(orchestrator, "classify_signal", lambda *_a, **_k: forced):
        trace = run_agent(QUESTION, feats, rpm=rpm, config=cfg, signal=x, fs=fs).trace
    flag = any(w.startswith("CONFLICT") for w in trace.warnings_or_conflicts)
    return trace.fault_class, flag


def error_propagation(cases):
    """H4: force every possible wrong label and count how often it reaches the final answer."""
    results = {}
    for cfg in ("C3", "C4", "C5"):
        total = propagated = corrected = flagged = false_flags = 0
        for label, _, x, fs, rpm in cases:
            feats = process_edge_window(x, fs=fs).features
            # The same check with the correct label: any conflict here is a false alarm
            false_flags += run_forced(label, feats, x, fs, rpm, cfg)[1]
            for wrong in [c for c in CLASSES if c != label]:
                final, flag = run_forced(wrong, feats, x, fs, rpm, cfg)
                total += 1
                propagated += final == wrong
                corrected += final == label
                flagged += flag
        results[cfg] = {"wrong_labels_injected": total, "propagated": round(propagated / total, 3),
                        "corrected": round(corrected / total, 3), "conflict_raised": round(flagged / total, 3),
                        "false_conflicts_on_correct_labels": round(false_flags / len(cases), 3)}
        print("H4", cfg, results[cfg])
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["cwru", "simulated"], default="cwru")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--max-segments", type=int, default=50, help="per CWRU recording")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()

    if tools.ML_LOAD_ERROR:
        raise SystemExit(f"Random Forest not available: {tools.ML_LOAD_ERROR}. Run: pip install -r requirements.txt")
    if args.data == "simulated":
        cases = sample_cases()
        note = "SIMULATED signals. Checks that the pipeline works; not a result."
        ablation, h4 = evaluate(cases), error_propagation(cases)
    else:
        import ml.classify
        cases, model = cwru_cases(args.raw_dir, args.max_segments)
        note = "Original CWRU 48 kHz drive-end recordings. Trained on loads 0-2 HP, tested on load 3 HP."
        with mock.patch.object(ml.classify, "_model", model):
            ablation, h4 = evaluate(cases), error_propagation(cases)

    if args.data == "simulated":
        print(note)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ablation_{args.data}.json"
    path.write_text(json.dumps({"data": note, "engine": "local rule-based engine, no LLM",
                                "ablation": ablation, "h4_error_propagation": h4}, indent=2), encoding="utf-8")
    print(f"{note}\nSaved {path}")


if __name__ == "__main__":
    main()
