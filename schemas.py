"""Shared contracts between layers. Do NOT change existing field names without telling the team."""
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class ClassifyResult(BaseModel):
    fault_class: str          # e.g. "normal", "inner_race", "outer_race", "ball"
    confidence: float         # 0.0 - 1.0
    anomaly_score: float
    top_features: List[str]   # e.g. ["kurtosis", "rms"]
    source: str = "random_forest"   # "random_forest" or "threshold_rules" (nominal confidence)


class EvidenceChunk(BaseModel):
    text: str
    source: str               # document name
    page: int
    score: float


class Diagnosis(BaseModel):
    diagnosis: str
    sensor_evidence: str
    document_evidence: List[EvidenceChunk]
    recommended_actions: str
    uncertainty: str
    human_should_verify: str


class ToolCallRecord(BaseModel):
    step: int
    tool_name: str
    inputs: Dict[str, Any]
    output_summary: str
    duration_ms: float


class AgentTrace(BaseModel):
    config: str                                # e.g. "C0", "C1", "C2", "C3", "C4", "C5"
    steps_taken: int
    max_steps: int = 5
    tools_called: List[ToolCallRecord] = Field(default_factory=list)
    llm_provider: str                          # "gemini" or "edge-expert-engine" (local rules)
    llm_model: str
    llm_latency_ms: float = 0.0
    warnings_or_conflicts: List[str] = Field(default_factory=list)
    fault_class: Optional[str] = None          # agent's final conclusion; None if the config cannot name one


class AgentResult(BaseModel):
    diagnosis: Diagnosis
    trace: AgentTrace
