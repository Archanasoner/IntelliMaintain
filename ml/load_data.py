import re
from pathlib import Path
import numpy as np
from scipy.io import loadmat

RAW_DIR = Path("data/raw")


def parse_name(path):
    """B007_1_123 -> ball, size 0.007, load 1, file 123"""
    stem = path.stem
    parts = stem.split("_")
    file_no = int(parts[-1])
    load = int(parts[-2])
    if stem.startswith("Time_Normal"):
        label, size = "normal", 0
    elif stem.startswith("IR"):
        label, size = "inner_race", int(parts[0][2:])
    elif stem.startswith("OR"):
        label, size = "outer_race", int(parts[0][2:])
    elif stem.startswith("B"):
        label, size = "ball", int(parts[0][1:])
    else:
        raise ValueError(f"Unknown file name: {stem}")
    return label, size, load, file_no


def load_signal(path, file_no):
    m = loadmat(path)
    key = f"X{file_no:03d}_DE_time"
    if key not in m:
        raise KeyError(f"{key} not found in {path.name}; keys: {list(m.keys())}")
    return m[key].ravel()


def window_signal(x, size=2048, overlap=0.5):
    step = int(size * (1 - overlap))
    n = (len(x) - size) // step + 1
    if n < 1:
        raise ValueError(f"Signal too short: need at least {size} samples")
    return np.stack([x[i * step: i * step + size] for i in range(n)])


def build_windows(raw_dir=RAW_DIR, size=2048, overlap=0.5):
    """Returns windows (N, size), labels (N,), loads (N,), sizes (N,), files (N,)"""
    W, y, loads, sizes, files = [], [], [], [], []
    for p in sorted(Path(raw_dir).rglob("*.mat")):
        label, fsize, load, file_no = parse_name(p)
        w = window_signal(load_signal(p, file_no), size, overlap)
        W.append(w)
        y += [label] * len(w)
        loads += [load] * len(w)
        sizes += [fsize] * len(w)
        files += [file_no] * len(w)
    return np.vstack(W), np.array(y), np.array(loads), np.array(sizes), np.array(files)


if __name__ == "__main__":
    W, y, loads, sizes, files = build_windows()
    print("Windows shape:", W.shape)
    print("\nWindows per class:")
    for c in np.unique(y):
        print(f"  {c}: {(y == c).sum()}")
    print("\nLoads present:", sorted(set(loads.tolist())))