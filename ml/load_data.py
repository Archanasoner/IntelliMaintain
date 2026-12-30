import re
from pathlib import Path
import numpy as np
from scipy.io import loadmat

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
LOAD_RPM = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}  # nominal speed at each motor load (HP)
TRAIN_FS_HZ = 48000.0  # sampling rate of the CWRU recordings listed below

# CWRU 48k Drive End file numbers -> (label, fault size in mils, load in HP)
FILE_INFO = {
    97: ("normal", 0, 0), 98: ("normal", 0, 1), 99: ("normal", 0, 2), 100: ("normal", 0, 3),
    109: ("inner_race", 7, 0), 110: ("inner_race", 7, 1), 111: ("inner_race", 7, 2), 112: ("inner_race", 7, 3),
    174: ("inner_race", 14, 0), 175: ("inner_race", 14, 1), 176: ("inner_race", 14, 2), 177: ("inner_race", 14, 3),
    213: ("inner_race", 21, 0), 214: ("inner_race", 21, 1), 215: ("inner_race", 21, 2), 217: ("inner_race", 21, 3),
    122: ("ball", 7, 0), 123: ("ball", 7, 1), 124: ("ball", 7, 2), 125: ("ball", 7, 3),
    189: ("ball", 14, 0), 190: ("ball", 14, 1), 191: ("ball", 14, 2), 192: ("ball", 14, 3),
    226: ("ball", 21, 0), 227: ("ball", 21, 1), 228: ("ball", 21, 2), 229: ("ball", 21, 3),
    135: ("outer_race", 7, 0), 136: ("outer_race", 7, 1), 137: ("outer_race", 7, 2), 138: ("outer_race", 7, 3),
    201: ("outer_race", 14, 0), 202: ("outer_race", 14, 1), 203: ("outer_race", 14, 2), 204: ("outer_race", 14, 3),
    238: ("outer_race", 21, 0), 239: ("outer_race", 21, 1), 240: ("outer_race", 21, 2), 241: ("outer_race", 21, 3),
}


def parse_name(path):
    """Works for names like B007_1_123.mat and for plain numbers like 112.mat"""
    stem = path.stem
    if stem.isdigit():
        file_no = int(stem)
        label, size, load = FILE_INFO[file_no]
        return label, size, load, file_no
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
        # A few original files store their signal under a neighbouring number; accept it if it is the only one
        others = [k for k in m if k.endswith("_DE_time")]
        if len(others) == 1:
            return m[others[0]].ravel()
        raise KeyError(f"{key} not found in {path.name}; keys: {list(m.keys())}")
    return m[key].ravel()


def read_cwru_mat(source, name):
    """
    Reads one CWRU .mat file, from a path or an upload, whether named 123.mat or B007_1_123.mat.
    Returns (signal, rpm or None, file number or None).
    """
    match = re.search(r"(\d+)\.mat$", name, re.I)
    file_no = int(match.group(1)) if match else None
    data = loadmat(source)
    keys = [k for k in data if k.endswith("_DE_time")]
    wanted = f"X{file_no:03d}_DE_time" if file_no is not None else None
    key = wanted if wanted in keys else (keys[0] if len(keys) == 1 else None)
    if key is None:
        raise ValueError(f"Could not tell which drive-end signal to use. Found: {keys or 'none'}. "
                         "Keep the original file name, for example 123.mat or B007_1_123.mat.")
    known = FILE_INFO.get(file_no)
    speed = data.get(key.replace("_DE_time", "RPM"))
    rpm = float(speed.ravel()[0]) if speed is not None else (LOAD_RPM[known[2]] if known else None)
    return data[key].ravel().astype(float), rpm, file_no if known else None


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