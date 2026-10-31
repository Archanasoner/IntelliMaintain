import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save plots, don't open windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

from features import FEATURE_NAMES

RESULTS = Path("ml/results")
MODELS = Path("ml/models")
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
CLASSES = ["normal", "inner_race", "outer_race", "ball"]


def make_model():
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    )


def evaluate(name, train_df, test_df):
    model = make_model()
    model.fit(train_df[FEATURE_NAMES], train_df["label"])
    pred = model.predict(test_df[FEATURE_NAMES])
    acc = accuracy_score(test_df["label"], pred)
    f1 = f1_score(test_df["label"], pred, average="macro")
    cm = confusion_matrix(test_df["label"], pred, labels=CLASSES)

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
    plt.close()

    print(f"\n[{name}] train={len(train_df)} test={len(test_df)}")
    print(f"  accuracy = {acc:.4f}   macro-F1 = {f1:.4f}")
    return {"train_size": len(train_df), "test_size": len(test_df),
            "accuracy": round(acc, 4), "macro_f1": round(f1, 4)}


df = pd.read_csv(RESULTS / "features.csv")
print("Loads present:", sorted(df["load"].unique().tolist()))
metrics = {}

# 1) Random split (note: overlapping windows leak, so expect very high scores)
train_df, test_df = train_test_split(
    df, test_size=0.3, stratify=df["label"], random_state=42)
metrics["random_split"] = evaluate("random_split", train_df, test_df)

# 2) Cross-load split if possible, otherwise cross-fault-size fallback
loads = set(df["load"].unique())
if 3 in loads and loads & {0, 1, 2}:
    train_df = df[df["load"].isin([0, 1, 2])]
    test_df = df[df["load"] == 3]
    metrics["cross_load"] = evaluate("cross_load", train_df, test_df)
else:
    print("\nNOTE: no load 3 data found -> cross-load split NOT possible.")
    print("Using cross-fault-size fallback (train 0.007/0.014, test 0.021).")
    normal = df[df["label"] == "normal"]
    cut = int(len(normal) * 0.7)             # normal split in time order
    train_df = pd.concat([df[df["fault_size"].isin([7, 14])], normal.iloc[:cut]])
    test_df = pd.concat([df[df["fault_size"] == 21], normal.iloc[cut:]])
    metrics["cross_fault_size_FALLBACK"] = evaluate(
        "cross_fault_size_FALLBACK", train_df, test_df)

# 3) Final model on all data, saved for classify_signal()
final = make_model()
final.fit(df[FEATURE_NAMES], df["label"])
joblib.dump({"model": final, "feature_names": FEATURE_NAMES},
            MODELS / "rf_final.joblib")
imp = pd.Series(final.feature_importances_, index=FEATURE_NAMES)
print("\nTop features:\n", imp.sort_values(ascending=False).head(5).round(3))
metrics["top_features"] = imp.sort_values(ascending=False).head(5).round(4).to_dict()

with open(RESULTS / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved: ml/results/metrics.json, confusion matrices, ml/models/rf_final.joblib")