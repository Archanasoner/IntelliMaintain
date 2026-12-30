"""
Envelope-spectrum check: looks for bearing fault tones in the raw signal itself.

A localized defect produces repeated impacts at a frequency fixed by bearing geometry and
shaft speed (BPFO, BPFI, BSF). Those impacts show up as peaks in the spectrum of the signal's
envelope. This check does not depend on the ML model or on its training sampling rate, so it
can confirm or contradict the model's label.
"""
from typing import Dict, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.signal import hilbert

# Mean peak-to-noise ratio needed to call a tone, and the lead needed over the next candidate.
MIN_SCORE = 5.0
MIN_LEAD = 1.4
# Coarsest frequency resolution (Hz) at which the fault tones can still be told apart.
MAX_RESOLUTION_HZ = 10.0


class EnvelopeResult(BaseModel):
    status: str                              # "tone_found", "no_tone", "inconclusive"
    fault_class: Optional[str] = None        # set only when status == "tone_found"
    peak_hz: Optional[float] = None          # measured frequency of the matching tone
    expected_hz: Optional[float] = None      # theoretical frequency it matches
    scores: Dict[str, float] = Field(default_factory=dict)
    note: str = ""


def envelope_spectrum(signal, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (frequencies in Hz, amplitude) of the signal's envelope."""
    x = np.asarray(signal, dtype=float).ravel()
    env = np.abs(hilbert(x - x.mean()))
    env = (env - env.mean()) * np.hanning(len(env))
    nfft = 4 * len(env)
    return np.fft.rfftfreq(nfft, 1.0 / fs), np.abs(np.fft.rfft(env, nfft))


def check_fault_tones(signal, fs: float, freqs: Dict[str, float]) -> EnvelopeResult:
    """signal: raw vibration, fs: sampling rate in Hz, freqs: output of fault_frequency_calc()."""
    x = np.asarray(signal, dtype=float).ravel()
    resolution = fs / len(x) if len(x) else float("inf")
    if resolution > MAX_RESOLUTION_HZ:
        return EnvelopeResult(
            status="inconclusive",
            note=(f"Signal too short for a fault-tone check ({len(x)} samples at {fs:.0f} Hz); "
                  f"at least {int(np.ceil(fs / MAX_RESOLUTION_HZ))} samples are needed."),
        )

    f, spec = envelope_spectrum(x, fs)

    # Fundamental plus two harmonics. Ball defects strike both races, so they excite 2x BSF.
    bases = {
        "outer_race": freqs["BPFO_hz"],
        "inner_race": freqs["BPFI_hz"],
        "ball": 2.0 * freqs["BSF_hz"],
    }
    top = min(3.5 * max(bases.values()), fs / 2)
    noise = float(np.median(spec[(f >= 10.0) & (f <= top)])) + 1e-12

    scores, peaks = {}, {}
    for name, base in bases.items():
        ratios = []
        for h in (1, 2, 3):
            tol = max(0.015 * base * h, 0.75 * resolution)
            band = np.where(np.abs(f - base * h) <= tol)[0]
            if len(band) == 0:
                continue
            i = band[np.argmax(spec[band])]
            ratios.append(spec[i] / noise)
            if h == 1:
                peaks[name] = float(f[i])
        scores[name] = round(float(np.mean(ratios)), 2) if ratios else 0.0

    ranked = sorted(scores, key=scores.get, reverse=True)
    best, second = ranked[0], ranked[1]
    if scores[best] < MIN_SCORE:
        return EnvelopeResult(status="no_tone", scores=scores,
                              note="No bearing fault tone stands out from the noise.")
    if scores[best] < MIN_LEAD * scores[second]:
        return EnvelopeResult(status="inconclusive", scores=scores,
                              note=f"Tones for {best} and {second} are too close to separate.")
    return EnvelopeResult(
        status="tone_found", fault_class=best, scores=scores,
        peak_hz=round(peaks[best], 1), expected_hz=round(bases[best], 1),
        note=f"Measured tone at {peaks[best]:.1f} Hz matches {best} ({bases[best]:.1f} Hz expected).",
    )
