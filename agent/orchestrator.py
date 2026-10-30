"""
Orchestrator: Bounded Agentic Copilot with Tool Execution Tracing,
Factorial Ablation Support (C0-C5), and H4 Stress-Test Safeguards.
"""
import time
from typing import Dict, List, Optional, Any, Tuple

from schemas import (
    Diagnosis,
    EvidenceChunk,
    ClassifyResult,
    ToolCallRecord,
    AgentTrace,
    AgentResult,
)
from agent.tools import classify_signal, retrieve_evidence, fault_frequency_calc
from agent.prompts import (
    SYSTEM_PROMPT,
    build_c0_prompt,
    build_c1_c2_prompt,
    build_c3_prompt,
    build_c4_c5_prompt,
)
from agent.llm import call_llm, parse_json

MAX_STEPS = 5


def _mock_answer(
    config: str,
    classify: Optional[ClassifyResult],
    freqs: Optional[Dict[str, float]],
    evidence: List[EvidenceChunk],
    warnings: List[str],
) -> dict:
    """Deterministic fallback when no LLM API key is present."""
    cites = "; ".join(f"[{e.source}, p.{e.page}]" for e in evidence) if evidence else "None (no documents)"
    fault_str = classify.fault_class if classify else "Undetermined (No classifier)"
    conf_str = f"{classify.confidence:.2f}" if classify else "N/A"
    anomaly_str = f"{classify.anomaly_score:.2f}" if classify else "N/A"
    features_str = ", ".join(classify.top_features) if classify else "None"
    freq_str = str(freqs) if freqs else "Not calculated"

    warn_text = " ".join(warnings) if warnings else "None detected."

    return {
        "diagnosis": f"[{config} MOCK] Suspected condition: {fault_str} (Confidence: {conf_str}).",
        "sensor_evidence": (
            f"Vibration anomaly score: {anomaly_str}. Primary feature indicators: {features_str}. "
            f"Bearing characteristic frequencies: {freq_str}."
        ),
        "recommended_actions": (
            f"Follow standard protocol from retrieved documentation: {cites}. "
            "Perform lubrication analysis and verify shaft alignment."
        ),
        "uncertainty": (
            f"MOCK MODE: Set GEMINI_API_KEY to activate live reasoning. Warnings: {warn_text}"
        ),
        "human_should_verify": (
            "Cross-verify FFT vibration spectrum against calculated bearing fault frequencies and conduct visual inspection."
        ),
    }


def run_agent(
    question: str,
    features: Dict[str, float],
    rpm: float = 1797.0,
    config: str = "C5",
) -> AgentResult:
    """
    Executes the IntelliMaintain agent under the specified ablation configuration:
    - C0: LLM-Only Baseline (Raw features summary only)
    - C1: Basic RAG (Dense retrieval only, no ML classifier)
    - C2: Improved RAG (Hybrid retrieval, no ML classifier)
    - C3: ML-Only (Classifier output only, no document retrieval)
    - C4: Basic RAG + ML Classifier
    - C5: Full System (Agentic dynamic routing, hybrid retrieval, physics frequencies, cross-check)

    Returns: AgentResult containing Diagnosis and detailed ExecutionTrace.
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

    # -------------------------------------------------------------
    # Step Execution based on Configuration
    # -------------------------------------------------------------

    # --- Tool: Classify Signal (Used in C3, C4, C5)
    if config in ("C3", "C4", "C5"):
        step += 1
        t0 = time.perf_counter()
        classify_res = classify_signal(features)
        t_dur = (time.perf_counter() - t0) * 1000.0

        tool_records.append(
            ToolCallRecord(
                step=step,
                tool_name="classify_signal",
                inputs={"features": features},
                output_summary=f"class={classify_res.fault_class}, conf={classify_res.confidence:.2f}, anomaly={classify_res.anomaly_score:.2f}",
                duration_ms=round(t_dur, 2),
            )
        )

        # Agentic check: Low confidence warning
        if classify_res.confidence < 0.70:
            warnings.append(
                f"Low classifier confidence ({classify_res.confidence:.2f}) on condition '{classify_res.fault_class}'."
            )

    # --- Tool: Fault Frequency Calc (Used dynamically in C5 or physics verification)
    if config == "C5":
        # The agent decides to compute frequencies to verify physical harmonics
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

    # --- Tool: Retrieve Evidence (Used in C1, C2, C4, C5)
    if config in ("C1", "C2", "C4", "C5"):
        step += 1
        rag_mode = "dense" if config in ("C1", "C4") else "hybrid"

        # Build search query
        if classify_res:
            query = f"{classify_res.fault_class} bearing defect {' '.join(classify_res.top_features)} maintenance inspection actions"
        else:
            # For C1 and C2, formulate query from features and question
            feat_keys = [k for k in features.keys() if features[k] > 3.0 or k in ("rms", "kurtosis")]
            query = f"bearing vibration {' '.join(feat_keys)} inspection guidelines"

        t0 = time.perf_counter()
        evidence = retrieve_evidence(query=query, k=3, mode=rag_mode)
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

        # Dynamic agent check: if evidence is sparse, agent triggers fallback retrieval in C5
        if config == "C5" and (not evidence or evidence[0].score < 0.65) and step < MAX_STEPS:
            step += 1
            fallback_query = "rolling bearing condition monitoring ISO general inspection"
            t0 = time.perf_counter()
            extra_ev = retrieve_evidence(query=fallback_query, k=2, mode="hybrid")
            evidence.extend(extra_ev)
            t_dur = (time.perf_counter() - t0) * 1000.0
            tool_records.append(
                ToolCallRecord(
                    step=step,
                    tool_name="retrieve_evidence (fallback)",
                    inputs={"query": fallback_query, "k": 2},
                    output_summary=f"Added {len(extra_ev)} supplementary chunks",
                    duration_ms=round(t_dur, 2),
                )
            )

    # Guardrail check
    assert step <= MAX_STEPS, f"Exceeded maximum tool steps: {step} > {MAX_STEPS}"

    # -------------------------------------------------------------
    # LLM Prompt Construction based on Config
    # -------------------------------------------------------------
    if config == "C0":
        user_prompt = build_c0_prompt(question, features, rpm)
    elif config in ("C1", "C2"):
        user_prompt = build_c1_c2_prompt(
            question, features, rpm, evidence, mode_label="Basic RAG" if config == "C1" else "Hybrid RAG"
        )
    elif config == "C3":
        user_prompt = build_c3_prompt(question, features, rpm, classify_res)
    elif config == "C4":
        user_prompt = build_c4_c5_prompt(
            question, features, rpm, classify_res, {}, evidence, is_full_agent=False
        )
    else:  # C5
        user_prompt = build_c4_c5_prompt(
            question, features, rpm, classify_res, freqs or {}, evidence, is_full_agent=True
        )

    # -------------------------------------------------------------
    # Call LLM (Gemini -> Anthropic -> Mock fallback)
    # -------------------------------------------------------------
    raw_llm_out, provider, model_name, llm_latency = call_llm(SYSTEM_PROMPT, user_prompt)

    if raw_llm_out:
        try:
            parsed = parse_json(raw_llm_out)
        except Exception as err:
            warnings.append(f"JSON parsing failed on LLM output ({err}); falling back to deterministic template.")
            parsed = _mock_answer(config, classify_res, freqs, evidence, warnings)
    else:
        parsed = _mock_answer(config, classify_res, freqs, evidence, warnings)

    # Assemble Diagnosis
    diagnosis = Diagnosis(
        diagnosis=parsed.get("diagnosis", "Unknown"),
        sensor_evidence=parsed.get("sensor_evidence", "No sensor evidence extracted"),
        document_evidence=evidence,
        recommended_actions=parsed.get("recommended_actions", "Consult machinery guidelines"),
        uncertainty=parsed.get("uncertainty", "High uncertainty"),
        human_should_verify=parsed.get("human_should_verify", "Perform standard visual inspection"),
    )

    # Assemble Trace
    trace = AgentTrace(
        config=config,
        steps_taken=step,
        max_steps=MAX_STEPS,
        tools_called=tool_records,
        llm_provider=provider,
        llm_model=model_name,
        llm_latency_ms=llm_latency,
        warnings_or_conflicts=warnings,
    )

    return AgentResult(diagnosis=diagnosis, trace=trace)
