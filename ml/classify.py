import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from schemas import ClassifyResult
from ml.features import extract_features
from ml.load_data import window_signal

_MODEL_PATH = Path(__file__).resolve().parent / "models" / "rf_final.joblib"
_bundle = joblib.load(_MODEL_PATH)
_model = _bundle["model"]
_feature_names = _bundle["feature_names"]
_top3 = [
    _feature_names[i]
    for i in np.argsort(_model.feature_importances_)[::-1][:3]
]


def classify_signal(signal) -> ClassifyResult:
    """signal: 1D vibration signal (list or array), at least 2048 samples."""
    x = np.asarray(signal, dtype=float).ravel()
    if len(x) < 2048:
        raise ValueError("Signal too short: need at least 2048 samples")

    windows = window_signal(x, size=2048, overlap=0.5)
    probs = _model.predict_proba(extract_features(windows)[_feature_names]).mean(axis=0)

    classes = list(_model.classes_)
    best = int(np.argmax(probs))
    return ClassifyResult(
        fault_class=str(classes[best]),
        confidence=float(probs[best]),
        anomaly_score=float(1.0 - probs[classes.index("normal")]),
        top_features=_top3,
    )


if __name__ == "__main__":
    from scipy.io import loadmat
    from ml.load_data import RAW_DIR, parse_name, load_signal

    for p in sorted(RAW_DIR.rglob("*.mat")):
        label, size, load, file_no = parse_name(p)
        sig = load_signal(p, file_no)[:20000]
        r = classify_signal(sig)
        print(f"{p.name:22s} true={label:11s} -> {r.fault_class:11s} "
              f"conf={r.confidence:.2f} anomaly={r.anomaly_score:.2f}")