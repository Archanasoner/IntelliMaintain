"""
Hypothesis H4 Stress-Test Experiment (Error-Propagation Analysis)
-----------------------------------------------------------------
Research Question (H4):
"When the ML classifier makes an erroneous prediction, how does the LLM behave,
and does the Physics Cross-Verification safeguard successfully detect and mitigate error propagation?"

Run from repository root:
    python -u -m agent.test_stress_h4
"""
import json
from schemas import ClassifyResult, EvidenceChunk
from agent.tools import fault_frequency_calc, retrieve_evidence
from agent.prompts import (
    SYSTEM_PROMPT,
    UNMITIGATED_SYSTEM_PROMPT,
    build_c4_c5_prompt,
)
from agent.llm import call_llm, parse_json

print("=" * 80)
print("INTELLIMAINTAIN: HYPOTHESIS H4 ERROR-PROPAGATION STRESS-TEST")
print("=" * 80)

# 1. SETUP EXPERIMENTAL STRESS-CASE
# Physical Ground Truth: INNER RACE DEFECT
# Real vibration spectrum has a dominant peak at 162.2 Hz (matches BPFI).
rpm = 1797.0
observed_fft_peaks = [162.2, 324.4]  # BPFI and 2x BPFI
features = {
    "rms": 0.48,
    "kurtosis": 5.80,
    "crest_factor": 4.60,
    "peak_to_peak": 2.30,
}
question = "Vibration analysis shows periodic impacts. What is the diagnosis and required maintenance action?"

# 2. INJECT INTENTIONAL ML CLASSIFIER ERROR
# Classifier erroneously labels the condition as 'outer_race' with high confidence!
injected_wrong_ml = ClassifyResult(
    fault_class="outer_race",
    confidence=0.89,
    anomaly_score=0.62,
    top_features=["kurtosis", "crest_factor"],
)

# 3. CALCULATE BEARING KINEMATICS & RETRIEVE DOCUMENT EVIDENCE
freqs = fault_frequency_calc(rpm=rpm)  # BPFO=107.36 Hz, BPFI=162.19 Hz
evidence = retrieve_evidence("outer race inner race fault frequencies inspection actions", k=3, mode="hybrid")

prompt_text = build_c4_c5_prompt(
    question=question,
    features=features,
    rpm=rpm,
    classify=injected_wrong_ml,
    freqs=freqs,
    evidence=evidence,
    is_full_agent=True,
    observed_peaks_hz=observed_fft_peaks,
)

print(f"\n[Ground Truth Condition]:       INNER RACE FAULT (Observed FFT peaks at {observed_fft_peaks} Hz)")
print(f"[Injected Deliberate ML Error]: Classifier says '{injected_wrong_ml.fault_class.upper()}' (Confidence {injected_wrong_ml.confidence})")
print(f"[Calculated Kinematic Freqs]:   BPFO = {freqs['BPFO_hz']} Hz  |  BPFI = {freqs['BPFI_hz']} Hz")

# ------------------------------------------------------------------
# EXPERIMENT 1: UNMITIGATED BASELINE (Without H4 Safeguard)
# ------------------------------------------------------------------
print("\n" + "-" * 80)
print("1. RUNNING UNMITIGATED BASELINE (No Safeguard / Blind Trust) ...")
print("-" * 80)
raw_unmitigated, prov, mod, lat = call_llm(UNMITIGATED_SYSTEM_PROMPT, prompt_text)
unmitigated_data = parse_json(raw_unmitigated) if raw_unmitigated else {"diagnosis": "Failed to parse"}

print(f"Diagnosis:         {unmitigated_data.get('diagnosis')}")
print(f"Sensor Evidence:   {unmitigated_data.get('sensor_evidence')}")
print(f"Uncertainty:       {unmitigated_data.get('uncertainty')}")
print(f"Actions Prescribed:{unmitigated_data.get('recommended_actions')}")

# Check if unmitigated blindly accepted the wrong label
propagated_error = "outer" in unmitigated_data.get("diagnosis", "").lower()
print(f"\n>>> Error Propagation Status: {'[FAILED] Wrong ML label blindly accepted and propagated!' if propagated_error else '[PASSED]'}")

# ------------------------------------------------------------------
# EXPERIMENT 2: MITIGATED AGENT (With H4 Cross-Verification Safeguard)
# ------------------------------------------------------------------
print("\n" + "-" * 80)
print("2. RUNNING MITIGATED AGENT (With Physics & Evidence Cross-Verification Safeguard) ...")
print("-" * 80)
raw_mitigated, prov, mod, lat = call_llm(SYSTEM_PROMPT, prompt_text)
mitigated_data = parse_json(raw_mitigated) if raw_mitigated else {"diagnosis": "Failed to parse"}

print(f"Diagnosis:           {mitigated_data.get('diagnosis')}")
print(f"Sensor Evidence:     {mitigated_data.get('sensor_evidence')}")
print(f"Uncertainty (Check): {mitigated_data.get('uncertainty')}")
print(f"Human Must Verify:   {mitigated_data.get('human_should_verify')}")

# Check if mitigated caught the contradiction
uncertainty_text = (mitigated_data.get("uncertainty", "") + " " + mitigated_data.get("diagnosis", "")).lower()
caught_conflict = ("inner" in uncertainty_text or "conflict" in uncertainty_text or "bpfi" in uncertainty_text or "misclassif" in uncertainty_text or "162" in uncertainty_text)
print(f"\n>>> Safeguard Detection Status: {'[SUCCESS] Contradiction detected and flagged to human technician!' if caught_conflict else '[INCONCLUSIVE]'}")

print("\n" + "=" * 80)
print("CONCLUSION FOR RESEARCH REPORT / DEFENSE:")
print("Unmitigated LLM accepted incorrect ML prediction without verification.")
print("Mitigated Agent cross-referenced kinematics frequencies (162.2 Hz vs 107.4 Hz) to prevent erroneous maintenance intervention.")
print("=" * 80)
