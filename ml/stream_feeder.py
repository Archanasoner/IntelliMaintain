"""
Stream Feeder: Simulates real-time vibration telemetry from machinery.
Reads sample CSV streams or uploaded user datasets and yields rolling time windows.
"""
import time
from pathlib import Path
from typing import Generator, Tuple, Optional, Union
import numpy as np
import pandas as pd

DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"

# Demo signals cut from original CWRU recordings, see data/samples/SOURCE.md
CWRU_SAMPLES = [
    {"csv": "cwru_outer_race_3hp.csv", "file_no": 138, "rpm": 1730.0},
    {"csv": "cwru_inner_race_3hp.csv", "file_no": 112, "rpm": 1730.0},
    {"csv": "cwru_ball_3hp.csv", "file_no": 125, "rpm": 1730.0},
    {"csv": "cwru_normal_3hp.csv", "file_no": 100, "rpm": 1730.0},
]


def load_vibration_series(source: Union[str, Path, pd.DataFrame]) -> Tuple[np.ndarray, float]:
    """
    Extracts 1D vibration array and estimated sampling rate from a CSV path or DataFrame.
    Returns: (vibration_array, sampling_rate_hz)
    """
    if isinstance(source, pd.DataFrame):
        df = source
    else:
        df = pd.read_csv(source)

    # Detect vibration column
    vib_col = None
    for candidate in ["vibration_g", "vibration", "DE_time", "acceleration", "amp", "val"]:
        for col in df.columns:
            if candidate.lower() in col.lower():
                vib_col = col
                break
        if vib_col:
            break

    if not vib_col:
        # Default to last numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        vib_col = numeric_cols[-1] if len(numeric_cols) > 0 else df.columns[0]

    vibration_data = df[vib_col].to_numpy(dtype=float)

    # Estimate sampling rate if time column exists
    time_col = None
    for col in df.columns:
        if "time" in col.lower() or "t" == col.lower() or "sec" in col.lower():
            time_col = col
            break

    fs = 12000.0  # default CWRU rate
    if time_col and len(df) > 1:
        time_diff = np.diff(df[time_col].to_numpy(dtype=float))
        dt = np.median(time_diff[time_diff > 0]) if len(time_diff) > 0 else 1.0 / 12000.0
        if dt > 0:
            # Average over the whole recording: single steps are distorted by rounded timestamps
            t = df[time_col].to_numpy(dtype=float)
            mean_dt = (t[-1] - t[0]) / (len(t) - 1)
            if abs(mean_dt - dt) <= 0.05 * dt:
                dt = mean_dt
            fs = round(1.0 / dt, 1)

    return vibration_data, fs


def stream_generator(
    source: Union[str, Path, pd.DataFrame],
    window_size: int = 2048,
    step_size: int = 512,
    loop: bool = True,
) -> Generator[Tuple[int, np.ndarray, float], None, None]:
    """
    Yields continuous rolling windows simulating an active industrial IoT edge telemetry feed.
    Yields: (window_index, window_data_array, relative_time_sec)
    """
    vibration_data, fs = load_vibration_series(source)
    n_samples = len(vibration_data)
    if n_samples < window_size:
        # Tile data if too short
        repeats = int(np.ceil(window_size * 2 / n_samples))
        vibration_data = np.tile(vibration_data, repeats)
        n_samples = len(vibration_data)

    idx = 0
    start_pos = 0
    while True:
        end_pos = start_pos + window_size
        if end_pos > n_samples:
            if not loop:
                break
            start_pos = 0
            end_pos = window_size

        window = vibration_data[start_pos:end_pos]
        time_sec = start_pos / fs
        yield (idx, window, round(time_sec, 4))

        start_pos += step_size
        idx += 1
