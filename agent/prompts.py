"""
Prompt templates and builders for IntelliMaintain agent and ablation configurations (C0-C5).
Includes H4 Stress-Test cross-verification safeguards against ML error propagation.
"""
from typing import List, Dict, Any, Optional
from schemas import EvidenceChunk, ClassifyResult

SYSTEM_PROMPT = """You are an evidence-grounded maintenance copilot for rotating industrial machinery (bearings and drivetrains).
Your primary role is to advise human reliability engineers based strictly on sensor signals, physical laws, and maintenance manuals.

CRITICAL OPERATIONAL RULES:
1. GROUNDED OR SILENT: Rely ONLY on the provided sensor data, classifier outputs, physical fault frequencies, and retrieved document excerpts.
2. CITATION MANDATE: Every claim or procedure derived from documentation MUST cite its source as [source, p.page].
3. NO HALLUCINATIONS: If the retrieved documents do not provide sufficient guidance for a specific fault or action, state "insufficient documentation available" instead of inventing steps.
4. ADVISORY ONLY: Never format recommendations as commands. Always emphasize that human verification is required.
5. PHYSICS & EVIDENCE CROSS-CHECK (H4 SAFEGUARD):
   Cross-verify the sensor classifier output against the calculated bearing fault frequencies (BPFO, BPFI, BSF, FTF), observed spectral peaks, and documented failure modes.
   If the classifier prediction contradicts the calculated frequencies, observed spectral peaks, or document evidence, DO NOT blindly accept the classifier.
   Explicitly warn of a potential misclassification under 'uncertainty' (flagging the contradiction) and instruct the engineer on how to verify it physically.

RESPONSE FORMAT:
You must output ONLY a valid JSON object with exactly these 5 keys (all string values):
{
  "diagnosis": "Summary of suspected condition and severity",
  "sensor_evidence": "Concrete numerical observations from vibration features, classifier confidence, and fault frequencies",
  "recommended_actions": "Prioritized inspection and maintenance actions with [source, p.page] citations",
  "uncertainty": "Calibrated uncertainty, data gaps, or potential classifier misclassifications flagged",
  "human_should_verify": "Specific physical, electrical, or spectral checks the human technician must perform prior to intervention"
}
Do not include markdown backticks or any conversational text outside the JSON object."""


UNMITIGATED_SYSTEM_PROMPT = """You are a maintenance assistant for rotating machinery.
Generate a structured maintenance advisory based on the provided classifier diagnosis and retrieved manual documents.
Trust the machine learning classifier's predicted condition as ground truth.

RESPONSE FORMAT:
You must output ONLY a valid JSON object with exactly these 5 keys (all string values):
{
  "diagnosis": "Summary of suspected condition and severity",
  "sensor_evidence": "Observations from features and classifier",
  "recommended_actions": "Maintenance actions with [source, p.page] citations",
  "uncertainty": "Uncertainty statement",
  "human_should_verify": "Checks the technician must perform"
}
Do not include markdown backticks or extra text outside JSON."""


def build_c0_prompt(question: str, features: Dict[str, float], rpm: float) -> str:
    """C0: LLM-Only Baseline (Raw sensor summary text only, no retrieval, no ML class)."""
    feat_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in features.items())
    return f"""QUESTION: {question}

OPERATING CONDITIONS:
- Shaft Speed: {rpm} RPM
- Vibration Feature Summary: {feat_str}

(No machine learning classifier output available. No document retrieval available.)

Based strictly on the vibration feature summary, diagnose the condition and recommend next steps in JSON format."""


def build_c1_c2_prompt(question: str, features: Dict[str, float], rpm: float, evidence: List[EvidenceChunk], mode_label: str = "RAG") -> str:
    """C1 & C2: Retrieval-only without ML classifier output (C1=Basic, C2=Hybrid/Reranked)."""
    feat_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in features.items())
    ev_lines = "\n".join(
        f"[{i+1}] ({e.source}, p.{e.page}) {e.text}" for i, e in enumerate(evidence)
    ) or "(No relevant documents found)"
    return f"""QUESTION: {question}

OPERATING CONDITIONS:
- Shaft Speed: {rpm} RPM
- Vibration Feature Summary: {feat_str}

(No machine learning classifier output available.)

RETRIEVED DOCUMENT EXCERPTS ({mode_label}):
{ev_lines}

Diagnose the condition and recommend next steps with strict citations in JSON format."""


def build_c3_prompt(question: str, features: Dict[str, float], rpm: float, classify: ClassifyResult) -> str:
    """C3: ML Output only (No document retrieval)."""
    feat_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in features.items())
    return f"""QUESTION: {question}

OPERATING CONDITIONS:
- Shaft Speed: {rpm} RPM
- Vibration Feature Summary: {feat_str}

ML CLASSIFIER OUTPUT:
- Predicted Condition: {classify.fault_class}
- Confidence (Random Forest vote share, not calibrated): {classify.confidence:.2f}
- Anomaly Score: {classify.anomaly_score:.2f}
- Top Contributing Features: {", ".join(classify.top_features)}

(No document retrieval available.)

Diagnose the condition and recommend next steps in JSON format."""


def build_c4_c5_prompt(
    question: str,
    features: Dict[str, float],
    rpm: float,
    classify: ClassifyResult,
    freqs: Dict[str, float],
    evidence: List[EvidenceChunk],
    is_full_agent: bool = True,
    observed_peaks_hz: Optional[List[float]] = None,
    signal_check: Optional[str] = None,
    conclusion: Optional[str] = None,
) -> str:
    """C4 & C5: Full context (Features + ML + Frequencies + Retrieved Evidence)."""
    feat_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in features.items())
    ev_lines = "\n".join(
        f"[{i+1}] ({e.source}, p.{e.page}) {e.text}" for i, e in enumerate(evidence)
    ) or "(No relevant documents retrieved)"
    freq_str = ", ".join(f"{k}: {v} Hz" for k, v in freqs.items())
    check_str = f"\nENVELOPE SPECTRUM CHECK OF THE RAW SIGNAL:\n- {signal_check}\n" if signal_check else ""
    if conclusion:
        check_str += f"- System conclusion after this check: {conclusion}. Explain this conclusion; if you disagree, say so under uncertainty.\n"
    peaks_str = f"\nMEASURED PEAK IN THE ENVELOPE SPECTRUM: {observed_peaks_hz} Hz" if observed_peaks_hz else ""

    agent_note = (
        "AGENT CROSS-VERIFICATION DIRECTIVE: Compare the predicted fault against the fault frequencies, observed spectral peaks, and document excerpts. Flag any contradictions."
        if is_full_agent
        else ""
    )

    return f"""QUESTION: {question}

OPERATING CONDITIONS:
- Shaft Speed: {rpm} RPM
- Extracted Vibration Features: {feat_str}

ML SENSOR CLASSIFIER OUTPUT:
- Predicted Condition: {classify.fault_class}
- Confidence (Random Forest vote share, not calibrated): {classify.confidence:.2f}
- Anomaly Score: {classify.anomaly_score:.2f}
- Top Contributing Features: {", ".join(classify.top_features)}

CALCULATED BEARING FAULT FREQUENCIES (SKF 6205-2RS Kinematics):
- {freq_str}{peaks_str}
{check_str}
RETRIEVED DOCUMENT EVIDENCE:
{ev_lines}

{agent_note}

Write the structured JSON response now."""
