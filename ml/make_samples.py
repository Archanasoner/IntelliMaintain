"""
Cuts the dashboard's demo signals from the original CWRU recordings: the first 0.5 s of four
3 HP recordings, which the model never saw in training. Values are not changed.

Run from the repository root:  python -m ml.make_samples
"""
import numpy as np
import pandas as pd

from ml.load_data import RAW_DIR, TRAIN_FS_HZ, load_signal
from ml.stream_feeder import CWRU_SAMPLES, DEFAULT_SAMPLES_DIR

SECONDS = 0.5


def main():
    DEFAULT_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for sample in CWRU_SAMPLES:
        x = load_signal(RAW_DIR / f"{sample['file_no']}.mat", sample["file_no"])[:int(SECONDS * TRAIN_FS_HZ)]
        pd.DataFrame({"time_sec": np.arange(len(x)) / TRAIN_FS_HZ, "vibration_g": x}).round(
            {"time_sec": 7, "vibration_g": 6}).to_csv(DEFAULT_SAMPLES_DIR / sample["csv"], index=False)
        print(f"{sample['csv']}: {len(x)} samples from {sample['file_no']}.mat")


if __name__ == "__main__":
    main()
