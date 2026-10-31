from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

N_BANDS = 8
FEATURE_NAMES = (
    ["rms", "kurtosis", "skewness", "crest_factor"]
    + [f"fft_band_{i + 1}" for i in range(N_BANDS)]
)


def extract_features(windows):
    """windows: array of shape (N, 2048). Returns a DataFrame (N, 12)."""
    windows = np.atleast_2d(windows)
    rows = []
    for w in windows:
        rms = np.sqrt(np.mean(w ** 2))
        crest = np.max(np.abs(w)) / rms if rms > 0 else 0.0

        spectrum = np.abs(np.fft.rfft(w)) ** 2
        spectrum = spectrum[1:]                       # drop the DC component
        bands = np.array_split(spectrum, N_BANDS)
        band_energy = np.array([b.sum() for b in bands])
        band_energy = band_energy / band_energy.sum()  # relative energy per band

        rows.append([rms, kurtosis(w), skew(w), crest, *band_energy])
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


if __name__ == "__main__":
    from load_data import build_windows

    W, y, loads, sizes, files = build_windows()
    X = extract_features(W)
    X["label"] = y
    X["load"] = loads
    X["fault_size"] = sizes
    X["file"] = files

    out = Path("ml/results")
    out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / "features.csv", index=False)

    print("Feature table:", X.shape)
    print("\nAverage of each feature per class:")
    print(X.groupby("label")[FEATURE_NAMES[:4]].mean().round(3))
    print("\nSaved to ml/results/features.csv")