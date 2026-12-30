"""
Trains and evaluates the Random Forest on the original CWRU recordings in data/raw.

Run from the repository root:  python -m ml.train

The saved model is trained on motor loads 0-2 HP only. Load 3 HP is never used for training, so
the evaluation and the demo signals (both from load 3) are unseen data.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from ml.features import FEATURE_NAMES, extract_features
from ml.load_data import FILE_INFO, build_windows

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODEL_PATH = HERE / "models" / "rf_final.joblib"
CLASSES = ["normal", "inner_race", "outer_race", "ball"]


def make_model():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)


def evaluate(name, X, y, train, test):
    model = make_model().fit(X[train], y[train])
    pred = model.predict(X[test])
    cm = confusion_matrix(y[test], pred, labels=CLASSES)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
    plt.close()
    scores = {"train_size": int(train.sum()), "test_size": int(test.sum()),
              "accuracy": round(accuracy_score(y[test], pred), 4),
              "macro_f1": round(f1_score(y[test], pred, average="macro"), 4)}
    print(name, scores)
    return model, pred, scores


def main():
    windows, y, loads, _, files = build_windows()
    missing = sorted(set(FILE_INFO) - set(files.tolist()))
    if missing:
        raise SystemExit(f"Missing CWRU recordings {missing}. Run: python -m ml.download_cwru")
    X = extract_features(windows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = {"data": "CWRU Bearing Data Center, 48 kHz drive end, 40 recordings, windows of 2048 samples"}

    # Neighbouring windows overlap, so a random split leaks. Kept only to show the size of the effect.
    idx_train, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    train = np.zeros(len(y), dtype=bool)
    train[idx_train] = True
    metrics["random_split_LEAKS"] = evaluate("random_split", X, y, train, ~train)[2]

    model, pred, scores = evaluate("cross_load", X, y, loads < 3, loads == 3)
    held_out = files[loads == 3]
    correct = pred == y[loads == 3]
    scores["split"] = "train on 0-2 HP, test on 3 HP"
    scores["accuracy_by_recording"] = {
        f"{n}.mat {FILE_INFO[n][0]} 0.{FILE_INFO[n][1]:03d} in": round(float(correct[held_out == n].mean()), 3)
        for n in sorted(set(held_out.tolist()))}
    metrics["cross_load"] = scores

    order = np.argsort(model.feature_importances_)[::-1][:5]
    metrics["top_features"] = {FEATURE_NAMES[i]: round(float(model.feature_importances_[i]), 4) for i in order}
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES}, MODEL_PATH, compress=3)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH.name} (trained on 0-2 HP) and metrics.json")


if __name__ == "__main__":
    main()
