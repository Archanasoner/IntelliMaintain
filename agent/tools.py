"""
P3 tools. Three functions the agent can call.

- classify_signal  : STUB until P1's real classifier is ready
- retrieve_evidence: STUB until P2's real retriever is ready (supports dense and hybrid modes)
- fault_frequency_calc: REAL (physics formulas based on bearing kinematics)

To swap in real code later, only change the body of the stubs
(keeping the function signature and return types identical).
"""
import math
from typing import List, Dict, Any, Optional

from schemas import ClassifyResult, EvidenceChunk


# ---------------------------------------------------------------- Tool 1 (Stub / Interface for P1)
def classify_signal(features: Dict[str, float]) -> ClassifyResult:
    """
    STUB for ML Classification.
    When P1 completes the ML module, this will be imported as:
        from ml.classifier import classify_signal
    """
    kurt = features.get("kurtosis", 3.0)
    rms = features.get("rms", 0.0)
    crest = features.get("crest_factor", 3.0)

    # Heuristic stub rule
    if kurt > 6.0 or crest > 5.0:
        fault, conf = "outer_race", 0.88
    elif kurt > 4.2:
        fault, conf = "inner_race", 0.76
    elif kurt < 2.5 and rms > 0.6:
        fault, conf = "ball", 0.68
    else:
        fault, conf = "normal", 0.92

    anomaly = min(1.0, max(0.0, (kurt - 3.0) / 10.0 + (rms * 0.4)))
    top_feats = []
    if kurt > 3.5:
        top_feats.append("kurtosis")
    if rms > 0.3:
        top_feats.append("rms")
    if crest > 4.0:
        top_feats.append("crest_factor")
    if not top_feats:
        top_feats = ["kurtosis", "rms"]

    return ClassifyResult(
        fault_class=fault,
        confidence=conf,
        anomaly_score=round(anomaly, 3),
        top_features=top_feats,
    )


# ---------------------------------------------------------------- Tool 2 (Stub / Interface for P2)
def retrieve_evidence(query: str, k: int = 3, mode: str = "hybrid") -> List[EvidenceChunk]:
    """
    STUB for Knowledge Base Retrieval.
    When P2 completes the RAG module, this will be imported as:
        from rag.retriever import retrieve_evidence
    mode: "dense" (Basic RAG - C1/C4) or "hybrid" (Hybrid + Rerank - C2/C5).
    """
    corpus = [
        EvidenceChunk(
            text="Outer race defects (BPFO) generate sharp repetitive impact shocks each time a rolling element passes the spall. This characteristically causes elevated kurtosis (> 5.0) and high crest factor in raw acceleration signals.",
            source="SKF_bearing_fault_analysis_guide.pdf",
            page=12,
            score=0.91 if mode == "hybrid" else 0.78,
        ),
        EvidenceChunk(
            text="When an outer or inner race bearing defect is detected at an early stage, inspect lubricant condition for metallic particles, recheck shaft alignment, and plan bearing replacement during the next scheduled maintenance window before secondary spalling occurs.",
            source="ISO_15243_rolling_bearings_damage.pdf",
            page=45,
            score=0.86 if mode == "hybrid" else 0.72,
        ),
        EvidenceChunk(
            text="Inner race defects (BPFI) produce impacts that modulate with shaft rotational frequency (1X) because the defect continuously moves through the loaded zone of the bearing, producing distinct 1X sidebands around BPFI harmonics.",
            source="NSK_bearing_maintenance_handbook.pdf",
            page=28,
            score=0.82 if mode == "hybrid" else 0.69,
        ),
        EvidenceChunk(
            text="Ball element defects produce vibration peaks at Ball Spin Frequency (BSF) and fundamental train cage frequency (FTF). Ball defect frequencies often exhibit double the spin frequency when contacting both raceways.",
            source="Vibration_Institute_bearing_diagnostics.pdf",
            page=19,
            score=0.79 if mode == "hybrid" else 0.65,
        ),
        EvidenceChunk(
            text="General maintenance guideline: Baseline vibration velocity RMS should be trended against ISO 10816 standards. Any sustained doubling of vibration velocity requires immediate spectrum analysis and acoustic lubrication checks.",
            source="General_Condition_Monitoring_Std_ISO10816.pdf",
            page=4,
            score=0.74 if mode == "hybrid" else 0.61,
        ),
    ]

    # Simple matching based on query keywords
    q_lower = query.lower()
    matched = [chunk for chunk in corpus if any(w in chunk.text.lower() for w in q_lower.split())]
    if not matched:
        matched = corpus

    return matched[:k]


# ---------------------------------------------------------------- Tool 3 (REAL - Bearing Kinematics)
def fault_frequency_calc(
    rpm: float,
    n_balls: int = 9,
    ball_d: float = 0.3126,
    pitch_d: float = 1.537,
    contact_angle_deg: float = 0.0,
) -> Dict[str, float]:
    """
    Bearing characteristic fault frequencies in Hz computed from kinematics.
    Defaults correspond to the CWRU drive-end bearing: SKF deep-groove ball bearing 6205-2RS.
    - Shaft speed frequency (fr) = RPM / 60
    - BPFO (Ball Pass Frequency Outer Race) = (n/2) * fr * (1 - (d/D)*cos(alpha))
    - BPFI (Ball Pass Frequency Inner Race) = (n/2) * fr * (1 + (d/D)*cos(alpha))
    - BSF  (Ball Spin Frequency) = (D/(2*d)) * fr * (1 - ((d/D)*cos(alpha))^2)
    - FTF  (Fundamental Train Frequency / Cage) = (fr/2) * (1 - (d/D)*cos(alpha))
    """
    fr = rpm / 60.0
    ratio = (ball_d / pitch_d) * math.cos(math.radians(contact_angle_deg))
    return {
        "shaft_hz": round(fr, 2),
        "BPFO_hz": round((n_balls / 2.0) * fr * (1.0 - ratio), 2),
        "BPFI_hz": round((n_balls / 2.0) * fr * (1.0 + ratio), 2),
        "BSF_hz": round((pitch_d / (2.0 * ball_d)) * fr * (1.0 - (ratio**2)), 2),
        "FTF_hz": round((fr / 2.0) * (1.0 - ratio), 2),
    }
