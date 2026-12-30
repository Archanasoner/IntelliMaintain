"""
Edge Detector: Sub-millisecond Tier 1 processing for real-time vibration stream.
Computes rolling time-domain metrics, checks fixed thresholds, and triggers the AI Agent Copilot.
"""
import time
from typing import Dict, Any, Tuple
import numpy as np
import scipy.stats
from pydantic import BaseModel

from ml.load_data import TRAIN_FS_HZ

try:
    from ml.classify import classify_signal as real_ml_classify
except Exception:
    real_ml_classify = None


class EdgeResult(BaseModel):
    is_anomaly: bool
    status: str                       # "NORMAL", "WARNING", "CRITICAL"
    features: Dict[str, float]        # rms, kurtosis, crest_factor, peak_to_peak
    dominant_freq_hz: float
    ml_class: str
    ml_confidence: float
    ml_source: str = "random_forest"  # or "threshold_rules" when the model is unavailable
    processing_ms: float


def process_edge_window(window: np.ndarray, fs: float = 12000.0) -> EdgeResult:
    """
    Sub-millisecond Edge Processing:
    Calculates time-domain features, finds FFT peak, and checks threshold breach.
    """
    t0 = time.perf_counter()
    x = np.asarray(window, dtype=float).ravel()

    # 1. Fast Feature Extraction
    rms = float(np.sqrt(np.mean(x**2)))
    kurt = float(scipy.stats.kurtosis(x, fisher=False))  # Pearson (Gaussian normal = 3.0)
    crest = float(np.max(np.abs(x)) / (rms + 1e-8))
    p2p = float(np.max(x) - np.min(x))
    skew = float(scipy.stats.skew(x))

    # 2. Fast FFT Spectrum Dominant Frequency
    n = len(x)
    fft_vals = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Ignore DC component (freq < 10 Hz)
    valid_idx = np.where(freqs >= 10.0)[0]
    if len(valid_idx) > 0:
        peak_idx = valid_idx[np.argmax(fft_vals[valid_idx])]
        dominant_freq = round(float(freqs[peak_idx]), 1)
    else:
        dominant_freq = 0.0

    # 3. Anomaly Decision Logic (fixed project thresholds, not from a standard)
    is_critical = (kurt >= 6.0) or (crest >= 5.5) or (rms >= 0.35)
    is_warning = (kurt >= 4.2) or (crest >= 4.5) or (rms >= 0.22)

    if is_critical:
        status = "CRITICAL"
        is_anomaly = True
    elif is_warning:
        status = "WARNING"
        is_anomaly = True
    else:
        status = "NORMAL"
        is_anomaly = False

    # 4. ML Classification (Person 1 Random Forest)
    ml_source = "threshold_rules"
    if real_ml_classify is not None and len(x) >= 2048:
        try:
            res = real_ml_classify(x)
            ml_class = res.fault_class
            ml_conf = res.confidence
            ml_source = "random_forest"
        except Exception:
            ml_class = "outer_race" if is_critical else ("inner_race" if is_warning else "normal")
            ml_conf = 0.85 if is_anomaly else 0.94
    else:
        if is_critical:
            ml_class = "outer_race"
            ml_conf = 0.88
        elif is_warning:
            ml_class = "inner_race"
            ml_conf = 0.76
        else:
            ml_class = "normal"
            ml_conf = 0.93

    # Some faults barely change kurtosis or RMS (CWRU 0.007 in ball fault). If the model was trained at
    # this sampling rate and sees a fault, raise a warning even when the thresholds are not crossed.
    if (not is_anomaly and ml_source == "random_forest" and ml_class != "normal"
            and abs(fs - TRAIN_FS_HZ) <= 0.05 * TRAIN_FS_HZ):
        status = "WARNING"
        is_anomaly = True

    dur_ms = (time.perf_counter() - t0) * 1000.0

    return EdgeResult(
        is_anomaly=is_anomaly,
        status=status,
        features={
            "rms": round(rms, 4),
            "kurtosis": round(kurt, 3),
            "crest_factor": round(crest, 3),
            "peak_to_peak": round(p2p, 4),
            "skewness": round(skew, 3),
        },
        dominant_freq_hz=dominant_freq,
        ml_class=ml_class,
        ml_confidence=round(ml_conf, 2),
        ml_source=ml_source,
        processing_ms=round(dur_ms, 2),
    )


if __name__ == "__main__":
    from ml.stream_feeder import stream_generator, DEFAULT_SAMPLES_DIR

    sample_csv = DEFAULT_SAMPLES_DIR / "cwru_outer_race_3hp.csv"
    gen = stream_generator(sample_csv, window_size=2048)

    print("Running Edge Detector Benchmark on 5 windows:")
    for i in range(5):
        w_idx, window, t_sec = next(gen)
        edge_res = process_edge_window(window, fs=TRAIN_FS_HZ)
        print(f"Window {w_idx} (t={t_sec}s) | Latency: {edge_res.processing_ms}ms | Status: {edge_res.status:8s} | "
              f"Kurtosis: {edge_res.features['kurtosis']:5.2f} | ML Class: {edge_res.ml_class} ({edge_res.ml_confidence})")
