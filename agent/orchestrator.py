"""
Orchestrator: Bounded Agentic Copilot with Tool Execution Tracing,
Factorial Ablation Support (C0-C5), Dual-Speed Reasoning (Instant Edge vs Cloud LLM),
and H4 Stress-Test Safeguards.
"""
import time
import re
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from schemas import (
    Diagnosis,
    EvidenceChunk,
    ClassifyResult,
    ToolCallRecord,
    AgentTrace,
    AgentResult,
)
from agent.tools import classify_signal, retrieve_evidence, fault_frequency_calc, ML_LOAD_ERROR
from ml.envelope import EnvelopeResult, check_fault_tones
from ml.load_data import TRAIN_FS_HZ
from agent.prompts import (
    SYSTEM_PROMPT,
    build_c0_prompt,
    build_c1_c2_prompt,
    build_c3_prompt,
    build_c4_c5_prompt,
)
from agent.llm import call_llm, parse_json

MAX_STEPS = 5
TOPIC_WORDS = ("fluting", "vfd", "electrical", "lubricat", "grease", "relubrication")

ACTION_VERBS = {
    'check', 'inspect', 'verify', 'replace', 'schedule', 'mount', 'lubricat',
    'replenish', 'trend', 'flush', 'clean', 'torque', 'align', 'overhaul', 'plan',
    'extract', 'install', 'maintain', 'relubricate', 'fill', 'avoid', 'confirm',
    'conduct', 'monitor', 'upgrade', 'purge'
}

IMPERATIVES = {
    'check', 'inspect', 'verify', 'replace', 'lubricate', 'relubricate', 'clean', 'flush', 'align', 'install',
    'mount', 'avoid', 'confirm', 'monitor', 'use', 'select', 'improve', 'review', 'ensure', 'measure', 'reduce',
    'correct', 'prevent', 'never', 'always', 'do'
}

# How each fault is described in manuals
FAULT_QUERY = {
    'outer_race': 'flaking or spalling of the outer ring raceway, rolling surfaces are spalled',
    'inner_race': 'flaking or spalling of the inner ring raceway, rolling surfaces are spalled',
    'ball': 'flaking or spalling of balls and rolling elements, rolling surfaces are spalled',
    'normal': 'monitoring a running machine: noise, vibration, temperature and lubricant condition',
}


def manual_instructions(text: str) -> List[str]:
    """
    Advice given in one passage of a published manual: the bullets under a heading such as
    "Actions" or "Measures" or, if there are none, sentences that tell the reader to do something.
    """
    bullets: List[str] = []
    in_advice = in_bullet = False
    for line in text.split("\n"):
        line = line.strip()
        bullet = re.match(r"[•▪■●]\s*(.+)", line)
        if bullet:
            in_bullet = in_advice
            if in_advice:
                bullets.append(bullet.group(1))
        elif in_bullet and re.match(r"[a-z(]", line) and not bullets[-1].endswith("."):
            bullets[-1] += " " + line
        else:
            in_bullet = False
            if re.search(r"\b(actions?|measures|countermeasures?)\s*:?$", line, re.I):
                in_advice = True
            elif line.endswith(":") or re.match(r"\d+(\.\d+)* [A-Z]", line):
                in_advice = False
    found = [b for b in bullets if len(b.split()) >= 3 and not b.lower().startswith("solution code")]
    if found:
        return found
    for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)):
        words = sentence.split()
        if not (5 <= len(words) <= 35) or not sentence.endswith(".") or re.search(r"[•▪■●]", sentence):
            continue
        advice = re.search(r"\b(should|must|shall) (not )?(be|always|never)\b", sentence) and any(
            v in sentence.lower() for v in ACTION_VERBS)
        if words[0].lower().strip(",") in IMPERATIVES or (advice and words[0].lower() != "not"):
            found.append(sentence)
    return found


def retrieve_for_advice(query: str, mode: str, k: int = 3, prefer_advice: bool = True) -> List[EvidenceChunk]:
    """Top k passages; with published manuals, passages that contain advice go first."""
    found = retrieve_evidence(query=query, k=4 * k, mode=mode)
    if not found or not prefer_advice or found[0].source.startswith("SYNTHETIC_"):
        return found[:k]
    # sorted() is stable, so the search order is kept within each group
    return sorted(found, key=lambda e: not manual_instructions(e.text))[:k]


def name_citations(report: Dict[str, str], evidence: List[EvidenceChunk]) -> Dict[str, str]:
    """Gemini often cites "[1, p.27]" or "[1]", using our list numbers. Writes the document name instead."""
    def named(match):
        n, page = int(match.group(1)), match.group(2)
        if not 1 <= n <= len(evidence):
            return match.group(0)
        return f"{evidence[n - 1].source}, p.{page or evidence[n - 1].page}"

    def rewrite(bracket):
        # One bracket can hold several citations: "[1, p.27, 2, p.64]"
        inner = bracket.group(1)
        if not re.fullmatch(r"\s*\d{1,2}(\s*,\s*p(age|\.)?\s*\d+)?(\s*[,;]\s*\d{1,2}(\s*,\s*p(age|\.)?\s*\d+)?)*\s*", inner):
            return bracket.group(0)
        return "[" + re.sub(r"(?<![\w.])(\d{1,2})(?:\s*,\s*p(?:age|\.)?\s*(\d+))?(?!\w)", named, inner) + "]"
    return {k: re.sub(r"\[([^\[\]]*)\]", rewrite, v) for k, v in report.items()}


def unverified_citations(text: str, evidence: List[EvidenceChunk]) -> List[str]:
    """Citations in the text, such as [Manual.pdf, p.7], that do not match a retrieved page."""
    retrieved = {(e.source.lower(), e.page) for e in evidence}
    cited = re.findall(r"([\w.\-]+\.pdf)\s*,\s*p(?:age|\.)?\s*(\d+)", text, re.I)
    return sorted({f"{source} p.{page}" for source, page in cited if (source.lower(), int(page)) not in retrieved})


def healthy_advice(evidence: List[EvidenceChunk]) -> str:
    return ("No repair is indicated. Keep monitoring noise, vibration, temperature and lubricant condition; "
            f"background reading: [{evidence[0].source}, p.{evidence[0].page}]")


def retrieval_query(fault: str) -> str:
    return FAULT_QUERY.get(fault, fault)


def extract_grounded_actions(
    evidence: List[EvidenceChunk],
) -> List[str]:
    """
    Dynamically extracts concrete, actionable maintenance protocols and literature
    grounding directly from the retrieved document chunks.
    """
    actions: List[str] = []
    seen = set()

    for chunk in evidence:
        if not chunk.source.startswith("SYNTHETIC_"):
            continue  # published manuals have no fixed layout; handled below
        cite = f"[{chunk.source}, p.{chunk.page}]"
        lines = [l.strip() for l in chunk.text.split("\n") if l.strip()]
        in_action_section = False

        for line in lines:
            line_lower = line.lower()
            if any(h in line_lower for h in [
                'recommended maintenance actions', 'required corrective protocol',
                'corrective measures', 'key rules', 'actions taken', 'preventive actions'
            ]):
                in_action_section = True
                # If the action is inline after a colon (e.g. "Preventive Actions: Install...")
                if ':' in line:
                    after_colon = line.split(':', 1)[1].strip()
                    if len(after_colon) > 25:
                        norm_cand = after_colon.lower()[:50]
                        if norm_cand not in seen:
                            seen.add(norm_cand)
                            actions.append(f"{after_colon} {cite}")
                continue

            if in_action_section and line.startswith('SECTION:'):
                in_action_section = False
                continue

            # Handle labeled action lines (e.g. "Grease Fill Quantity: ...", "Relubrication Interval: ...")
            for label_prefix in ['grease fill quantity:', 'relubrication interval:', 'corrective actions:', 'preventive actions:']:
                if line_lower.startswith(label_prefix):
                    clean_labeled = line.split(':', 1)[1].strip()
                    if len(clean_labeled) > 20 and clean_labeled.lower()[:50] not in seen:
                        seen.add(clean_labeled.lower()[:50])
                        actions.append(f"{clean_labeled} {cite}")

            m = re.match(r'^(?:\d+[\.\)]\s*|[\-\*]\s*)(.+)', line)
            candidate = m.group(1).strip() if m else ''

            if not candidate and in_action_section:
                candidate = line

            if candidate:
                first_word = candidate.split()[0].lower().rstrip(':.,')
                has_action = (first_word in ACTION_VERBS) or any(
                    v in candidate.lower() for v in ['replenishment', 'lubrication', 'replacement', 'induction heating', 'alignment', 'relubricate']
                )
                if in_action_section or has_action:
                    if len(candidate) > 20 and not any(candidate.lower().startswith(x) for x in [
                        'number of', 'ball diameter', 'pitch diameter', 'contact angle', 'key diagnostic', 'spectral peak'
                    ]):
                        norm_cand = candidate.lower()[:50]
                        if norm_cand not in seen:
                            seen.add(norm_cand)
                            actions.append(f"{candidate} {cite}")

    actions = actions[:3]
    for chunk in evidence:
        if chunk.source.startswith("SYNTHETIC_"):
            continue
        for item in manual_instructions(chunk.text):
            if len(actions) < 3 and not any(item.lower()[:50] in a.lower() for a in actions):
                actions.append(f"{item} [{chunk.source}, p.{chunk.page}]")

    if not actions:
        return ["No specific maintenance action was found in the retrieved pages. Ask a qualified engineer before acting."]
    return actions[:3]


def _synthesize_expert_advisory(
    config: str,
    classify: Optional[ClassifyResult],
    freqs: Optional[Dict[str, float]],
    evidence: List[EvidenceChunk],
    warnings: List[str],
    features: Dict[str, float],
    question: str = "",
    fault: Optional[str] = None,
    envelope: Optional[EnvelopeResult] = None,
) -> dict:
    """
    Domain synthesis dynamically grounded in retrieved manuals and physical kinematics.
    Respects experimental ablation arms (C0-C5) so baseline vs integrated behavior is authentic.
    """
    kurt = features.get("kurtosis", 3.0)
    rms = features.get("rms", 0.1)
    crest = features.get("crest_factor", 3.0)
    q_lower = question.lower()

    # --- C0: Baseline Model (No Retrieval, No Classifier)
    if config == "C0":
        is_elevated = (kurt >= 4.2) or (rms >= 0.25) or (crest >= 4.5)
        if is_elevated:
            diagnosis = f"Unlocalized Vibration Anomaly Detected (Raw Signal Alert). Severity: Undetermined (No Classifier / No Kinematics)."
            sensor_evidence = (
                f"Raw telemetry summary indicates elevated energy (Kurtosis {kurt:.2f}, RMS {rms:.3f}g, Crest Factor {crest:.2f}). "
                f"Specific bearing raceway or rolling element cannot be isolated without supervised classification and kinematic modeling."
            )
            actions = (
                "1. Visually inspect motor housing, mounting bolts, and coupling for general wear.\n"
                "2. Check bearing lubricant level and housing temperature manually.\n"
                "3. Escalate to vibration specialist for spectral diagnostic survey."
            )
        else:
            diagnosis = "Baseline Vibration Within Generic Range (Unverified against ISO Standards)."
            sensor_evidence = f"Kurtosis ({kurt:.2f}) and RMS ({rms:.3f}g) appear low. No automated classification or standard lookup executed."
            actions = (
                "1. Continue periodic manual walk-around checks.\n"
                "2. Record basic operating temperature and acoustic noise."
            )
        return {
            "diagnosis": diagnosis,
            "sensor_evidence": sensor_evidence,
            "recommended_actions": actions,
            "uncertainty": "High epistemic uncertainty: C0 baseline operates without ML classification or technical manual grounding.",
            "human_should_verify": "Perform full FFT spectral measurement and consult OEM bearing maintenance manual manually.",
        }

    # --- C1 / C2: Retrieval Only (No Classifier)
    if config in ("C1", "C2") and classify is None:
        action_items = extract_grounded_actions(evidence)
        actions = "\n".join(f"{idx + 1}. {act}" for idx, act in enumerate(action_items))
        top_src = f"[{evidence[0].source}, p.{evidence[0].page}]" if evidence else "Retrieved Manual"
        mode_name = "Basic Dense RAG (C1)" if config == "C1" else "Hybrid BM25+Dense RAG (C2)"
        if (kurt >= 4.2) or (rms >= 0.25):
            diagnosis = f"Literature-Guided Vibration Anomaly Assessment via {mode_name} (ML Classifier Disabled)."
            sensor_evidence = (
                f"Elevated sensor metrics (Kurtosis {kurt:.2f}, RMS {rms:.3f}g) matched against maintenance manuals. "
                f"Primary retrieved reference: {top_src}. Fault class confidence cannot be quantified without ML model."
            )
        else:
            diagnosis = f"Routine Telemetry & Literature Lookup via {mode_name} (ML Classifier Disabled)."
            sensor_evidence = f"Telemetry metrics (Kurtosis {kurt:.2f}, RMS {rms:.3f}g) evaluated against retrieved documentation ({top_src})."
        return {
            "diagnosis": diagnosis,
            "sensor_evidence": sensor_evidence,
            "recommended_actions": actions,
            "uncertainty": f"Moderate uncertainty: {mode_name} provides manual grounding, but lacks supervised ML defect localization.",
            "human_should_verify": "Verify exact fault frequency (BPFO/BPFI/BSF) on FFT analyzer to confirm component defect.",
        }

    # `fault` is the agent's conclusion; it differs from the classifier label only when the
    # fault-tone check contradicts it.
    ml_label = classify.fault_class if classify else "undetermined"
    fault = fault or ml_label
    rules_only = classify is not None and classify.source != "random_forest"
    source_name = "Threshold rules" if rules_only else "Random Forest"
    warn_text = " ".join(warnings) if warnings else "None"

    def ml_text() -> str:
        score = "nominal confidence" if rules_only else "confidence"
        return f"{source_name} label: {ml_label} ({conf*100:.0f}% {score}), anomaly score {anomaly:.2f}."

    def tone_text(name: str, expected: Optional[float]) -> str:
        """States only what was actually measured in the signal."""
        if envelope is not None and envelope.status == "tone_found" and envelope.fault_class == fault:
            return f"Envelope spectrum shows a tone at {envelope.peak_hz} Hz, matching {name} ({envelope.expected_hz} Hz)."
        if envelope is not None and envelope.status == "no_tone":
            return "Envelope spectrum shows no bearing fault tone."
        if envelope is not None:
            return envelope.note
        theory = f" Theoretical {name} is {expected} Hz." if expected else ""
        return f"{name} was not checked against a raw signal in this run.{theory}"

    conf = classify.confidence if classify else 0.80
    anomaly = classify.anomaly_score if classify else 0.50

    if config == "C3":
        # Classifier only — strictly NO RAG citations
        if fault == "outer_race":
            actions = (
                "1. Inspect drive-end bearing grease for metallic debris and signs of outer ring spalling.\n"
                "2. Check motor-to-driven shaft coupling alignment.\n"
                "3. Schedule bearing replacement during next planned outage."
            )
        elif fault == "inner_race":
            actions = (
                "1. Check shaft rotational sidebands and inspect inner ring load-zone wear.\n"
                "2. Inspect motor shaft journal seat for fretting corrosion.\n"
                "3. Replace bearing using controlled thermal mounting (no impact hammering)."
            )
        elif fault == "ball":
            actions = (
                "1. Inspect rolling elements and cage immediately to prevent seizure.\n"
                "2. Check bearing cavity for brass cage wear particles.\n"
                "3. Replace complete bearing unit promptly."
            )
        else:
            actions = (
                "1. Continue normal scheduled condition monitoring.\n"
                "2. Maintain standard lubrication intervals."
            )
    else:
        # C4 / C5: Dynamically extract action items directly from retrieved literature chunks
        if fault == "normal" and evidence and not any(k in q_lower for k in TOPIC_WORDS):
            action_items = [healthy_advice(evidence)]
        else:
            action_items = extract_grounded_actions(evidence)
        actions = "\n".join(f"{idx + 1}. {act}" for idx, act in enumerate(action_items))

    if fault == "outer_race":
        bpfo = freqs.get("BPFO_hz", 107.4) if freqs else 107.4
        diagnosis = f"Detected localized outer raceway spalling (BPFO defect) on the drive-end bearing. Severity: Moderate (Impact stage)."
        sensor_evidence = (
            f"{ml_text()} Kurtosis {kurt:.2f}, crest factor {crest:.2f}. "
            f"{tone_text('BPFO', freqs.get('BPFO_hz') if freqs else None)}"
        )
        uncertainty = f"Warnings: {warn_text}"
        verify = f"Perform FFT spectrum check to confirm energy concentration at BPFO ({bpfo} Hz). Check bearing housing temperature with thermal probe (< 70°C)."

    elif fault == "inner_race":
        bpfi = freqs.get("BPFI_hz", 162.2) if freqs else 162.2
        diagnosis = f"Detected inner raceway fatigue flaking (BPFI defect) on the motor shaft journal. Severity: High (Load-zone modulated)."
        sensor_evidence = (
            f"{ml_text()} Kurtosis {kurt:.2f}, crest factor {crest:.2f}. "
            f"{tone_text('BPFI', freqs.get('BPFI_hz') if freqs else None)}"
        )
        uncertainty = f"Warnings: {warn_text}"
        verify = f"Confirm 1X shaft sidebands around {bpfi} Hz. Check shaft radial runout and journal tolerances."

    elif fault == "ball":
        bsf = freqs.get("BSF_hz", 70.6) if freqs else 70.6
        ftf = freqs.get("FTF_hz", 11.9) if freqs else 11.9
        diagnosis = f"Detected rolling element (ball) surface spalling. Severity: Critical (High risk of cage seizure)."
        sensor_evidence = (
            f"{ml_text()} Kurtosis {kurt:.2f}, crest factor {crest:.2f}. "
            f"{tone_text('2x BSF', round(2 * freqs['BSF_hz'], 1) if freqs else None)}"
        )
        uncertainty = f"Ball damage can progress rapidly. Warnings: {warn_text}"
        verify = f"Check for cage pocket wear and acoustic grinding noise using electronic stethoscope near {bsf} Hz / {ftf} Hz."

    else:
        diagnosis = "No bearing fault identified."
        sensor_evidence = (
            f"{ml_text()} RMS {rms:.3f}g, kurtosis {kurt:.2f}. "
            f"{tone_text('Fault frequency', None)}"
        )
        uncertainty = f"Warnings: {warn_text}"
        verify = "Perform routine visual check of motor foundation bolts and grease seal integrity."

    if config in ("C4", "C5") and any(k in q_lower for k in TOPIC_WORDS):
        uncertainty += (" The question mentions a lubrication or electrical cause: the cited pages cover it, "
                        "but the vibration signal alone does not confirm it.")

    return {
        "diagnosis": diagnosis,
        "sensor_evidence": sensor_evidence,
        "recommended_actions": actions,
        "uncertainty": uncertainty,
        "human_should_verify": verify,
    }


def run_agent(
    question: str,
    features: Dict[str, float],
    rpm: float = 1797.0,
    config: str = "C5",
    signal: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    fast_mode: bool = True,
    **kwargs,
) -> AgentResult:
    """
    Executes the IntelliMaintain agent under the specified ablation configuration (C0 - C5).
    - fast_mode=True: Sub-millisecond instant synthesis (< 50ms) using dynamic grounded domain engine.
    - signal / fs: raw vibration window and its sampling rate in Hz. C5 needs both for the fault-tone check.
    - fast_mode=False: Asks Gemini to write the report. If that fails, the local rules write it and a warning says so.
    """
    config = config.upper()
    valid_configs = {"C0", "C1", "C2", "C3", "C4", "C5"}
    if config not in valid_configs:
        raise ValueError(f"Invalid config '{config}'. Must be one of {valid_configs}")

    tool_records: List[ToolCallRecord] = []
    warnings: List[str] = []
    step = 0

    classify_res: Optional[ClassifyResult] = None
    freqs: Optional[Dict[str, float]] = None
    evidence: List[EvidenceChunk] = []

    # --- Tool 1: Classify Signal (C3, C4, C5)
    if config in ("C3", "C4", "C5"):
        step += 1
        t0 = time.perf_counter()
        sig_input = signal if signal is not None and len(signal) >= 2048 else features
        classify_res = classify_signal(sig_input)
        t_dur = (time.perf_counter() - t0) * 1000.0

        tool_records.append(
            ToolCallRecord(
                step=step,
                tool_name="classify_signal",
                inputs={"features": features, "has_raw_signal": signal is not None},
                output_summary=f"source={classify_res.source}, class={classify_res.fault_class}, conf={classify_res.confidence:.2f}, anomaly={classify_res.anomaly_score:.2f}",
                duration_ms=round(t_dur, 2),
            )
        )

        if classify_res.confidence < 0.70:
            warnings.append(f"Low classifier confidence ({classify_res.confidence:.2f}) on condition '{classify_res.fault_class}'.")

        if classify_res.source != "random_forest":
            if sig_input is signal:
                warnings.append(f"Random Forest model not used ({ML_LOAD_ERROR or 'classification error'}); label comes from simple threshold rules.")
            else:
                warnings.append("No raw signal supplied; label comes from simple threshold rules, not the Random Forest.")
        elif fs and abs(fs - TRAIN_FS_HZ) > 0.05 * TRAIN_FS_HZ:
            warnings.append(f"Signal sampled at {fs/1000:.1f} kHz but the Random Forest was trained at {TRAIN_FS_HZ/1000:.0f} kHz, so its confidence is not reliable here.")

    # `fault` is the working conclusion: the classifier label unless the signal contradicts it
    fault = classify_res.fault_class if classify_res else None
    envelope: Optional[EnvelopeResult] = None

    # --- Tool 2: Fault Frequency Calc (C5 Dynamic Agent)
    if config == "C5":
        step += 1
        t0 = time.perf_counter()
        freqs = fault_frequency_calc(rpm=rpm)
        t_dur = (time.perf_counter() - t0) * 1000.0

        tool_records.append(
            ToolCallRecord(
                step=step,
                tool_name="fault_frequency_calc",
                inputs={"rpm": rpm, "bearing": "SKF 6205-2RS"},
                output_summary=f"BPFO={freqs['BPFO_hz']}Hz, BPFI={freqs['BPFI_hz']}Hz, BSF={freqs['BSF_hz']}Hz",
                duration_ms=round(t_dur, 2),
            )
        )

        # --- Tool 3: check the raw signal for those frequencies and cross-verify the ML label
        if signal is not None and fs:
            step += 1
            t0 = time.perf_counter()
            envelope = check_fault_tones(signal, fs, freqs)
            t_dur = (time.perf_counter() - t0) * 1000.0
            tool_records.append(
                ToolCallRecord(
                    step=step,
                    tool_name="check_fault_tones",
                    inputs={"n_samples": len(signal), "fs_hz": fs},
                    output_summary=f"{envelope.status}: {envelope.note}",
                    duration_ms=round(t_dur, 2),
                )
            )
            if envelope.status == "tone_found" and envelope.fault_class != fault:
                warnings.append(
                    f"CONFLICT: classifier says {fault}, but the signal shows {envelope.fault_class} impacts at "
                    f"{envelope.peak_hz} Hz ({envelope.expected_hz} Hz expected). Using {envelope.fault_class}; confirm on site."
                )
                fault = envelope.fault_class
            elif envelope.status == "no_tone" and fault != "normal":
                warnings.append(f"The signal check could not confirm {fault}. It misses many real faults, so this does not mean the label is wrong.")
            elif envelope.status == "inconclusive":
                warnings.append(f"Fault-tone check inconclusive. {envelope.note}")

    # --- Tool 4: Retrieve Evidence (C1, C2, C4, C5)
    if config in ("C1", "C2", "C4", "C5"):
        step += 1
        rag_mode = "dense" if config in ("C1", "C4") else "hybrid"
        q_lower = question.lower()

        if any(k in q_lower for k in TOPIC_WORDS):
            query = question
        elif classify_res:
            query = retrieval_query(fault)
        else:
            feat_keys = [k for k in features.keys() if features[k] > 3.0 or k in ("rms", "kurtosis")]
            query = f"{question} bearing vibration {' '.join(feat_keys)} inspection guidelines".strip()

        t0 = time.perf_counter()
        evidence = retrieve_for_advice(query, rag_mode, prefer_advice=fault != "normal")
        t_dur = (time.perf_counter() - t0) * 1000.0

        tool_records.append(
            ToolCallRecord(
                step=step,
                tool_name="retrieve_evidence",
                inputs={"query": query, "k": 3, "mode": rag_mode},
                output_summary=f"Retrieved {len(evidence)} chunks (top score: {evidence[0].score if evidence else 0.0:.2f})",
                duration_ms=round(t_dur, 2),
            )
        )

    assert step <= MAX_STEPS

    # --- Reasoning Synthesis (Fast Mode vs Cloud LLM)
    llm_latency = 0.0
    if fast_mode:
        provider = "edge-expert-engine"
        model_name = "instant-domain-synthesizer-v2"
        parsed = _synthesize_expert_advisory(config, classify_res, freqs, evidence, warnings, features, question=question, fault=fault, envelope=envelope)
    else:
        # Cloud LLM Call
        if config == "C0":
            user_prompt = build_c0_prompt(question, features, rpm)
        elif config in ("C1", "C2"):
            user_prompt = build_c1_c2_prompt(
                question, features, rpm, evidence, mode_label="Basic RAG" if config == "C1" else "Hybrid RAG"
            )
        elif config == "C3":
            user_prompt = build_c3_prompt(question, features, rpm, classify_res)
        elif config == "C4":
            user_prompt = build_c4_c5_prompt(question, features, rpm, classify_res, {}, evidence, is_full_agent=False)
        else:
            user_prompt = build_c4_c5_prompt(question, features, rpm, classify_res, freqs or {}, evidence, is_full_agent=True,
                                             signal_check=envelope.note if envelope else "Not run: no raw signal.", conclusion=fault)

        answer = call_llm(SYSTEM_PROMPT, user_prompt)
        llm_latency = answer.latency_ms
        if answer.text:
            provider, model_name = answer.provider, answer.model
            parsed = name_citations(parse_json(answer.text), evidence)
            bad = unverified_citations(" ".join(parsed.values()), evidence)
            if bad:
                warnings.append(f"Gemini cited pages that were not retrieved: {', '.join(bad)}. Do not rely on them.")
            if warnings:
                parsed["uncertainty"] += f" System warnings: {' '.join(warnings)}"
        else:
            # Say so plainly: this report must never look as if Gemini wrote it
            provider, model_name = "edge-expert-engine", "instant-domain-synthesizer-v2"
            warnings.append(f"Gemini was not used ({answer.error}). This report was written by the local rules.")
            parsed = _synthesize_expert_advisory(config, classify_res, freqs, evidence, warnings, features, question=question, fault=fault, envelope=envelope)

    diagnosis = Diagnosis(
        diagnosis=parsed.get("diagnosis", "Undetermined"),
        sensor_evidence=parsed.get("sensor_evidence", "No sensor evidence extracted"),
        document_evidence=evidence,
        recommended_actions=parsed.get("recommended_actions", "Follow general machinery maintenance guidelines"),
        uncertainty=parsed.get("uncertainty", "High uncertainty"),
        human_should_verify=parsed.get("human_should_verify", "Perform standard physical inspection"),
    )

    trace = AgentTrace(
        config=config,
        steps_taken=step,
        max_steps=MAX_STEPS,
        tools_called=tool_records,
        llm_provider=provider,
        llm_model=model_name,
        llm_latency_ms=round(llm_latency, 2),
        warnings_or_conflicts=warnings,
        fault_class=fault,
    )

    return AgentResult(diagnosis=diagnosis, trace=trace)
