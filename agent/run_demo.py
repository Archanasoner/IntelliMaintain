"""
Demo script for IntelliMaintain Agent Layer (Person 3).
Run from the repository root:
    python -m agent.run_demo
"""
import os
from agent.orchestrator import run_agent

print("=" * 70)
print("INTELLIMAINTAIN AGENT LAYER (Person 3 Demonstration)")
print("=" * 70)

features = {
    "rms": 0.45,
    "kurtosis": 7.82,
    "skewness": 0.31,
    "crest_factor": 5.24,
    "peak_to_peak": 2.15,
}
rpm = 1797.0
question = "Drive-end bearing vibration is rising with repetitive shock impacts. What is the diagnosis and required action?"

# 1. Run Full Agent System (C5)
print("\n>>> Running Full Agentic System (Config C5) ...")
result_c5 = run_agent(question=question, features=features, rpm=rpm, config="C5")

print("\n--- DIAGNOSIS OUTPUT ---")
print(f"Diagnosis:           {result_c5.diagnosis.diagnosis}")
print(f"Sensor Evidence:     {result_c5.diagnosis.sensor_evidence}")
print(f"Document Evidence:   {len(result_c5.diagnosis.document_evidence)} cited chunks")
print(f"Recommended Actions: {result_c5.diagnosis.recommended_actions}")
print(f"Uncertainty:         {result_c5.diagnosis.uncertainty}")
print(f"Human Must Verify:   {result_c5.diagnosis.human_should_verify}")

print("\n--- EXECUTION TRACE (For UI & Eval) ---")
print(f"Config:       {result_c5.trace.config}")
print(f"Steps Taken:  {result_c5.trace.steps_taken} / {result_c5.trace.max_steps}")
print(f"LLM Provider: {result_c5.trace.llm_provider} ({result_c5.trace.llm_model})")
print(f"LLM Latency:  {result_c5.trace.llm_latency_ms} ms")
print("Tools Called:")
for rec in result_c5.trace.tools_called:
    print(f"  [Step {rec.step}] {rec.tool_name} ({rec.duration_ms} ms) -> {rec.output_summary}")

# 2. Demonstrate Factorial Ablation support (e.g. C0 vs C3 vs C5)
print("\n" + "=" * 70)
print(">>> Testing Factorial Ablation Switching (C0, C3, C5) ...")
for cfg in ["C0", "C3", "C5"]:
    res = run_agent(question=question, features=features, rpm=rpm, config=cfg)
    print(f"Config {cfg:2s} -> Steps: {res.trace.steps_taken}, Tools: {[t.tool_name for t in res.trace.tools_called]}, Provider: {res.trace.llm_provider}")

print("\n" + "=" * 70)
print("All agent layer tests executed successfully.")
print("=" * 70)
