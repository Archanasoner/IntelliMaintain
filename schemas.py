"""Shared contracts between layers. Do NOT change field names without telling the team."""
from pydantic import BaseModel
from typing import List


class ClassifyResult(BaseModel):
    fault_class: str          # e.g. "normal", "inner_race", "outer_race", "ball"
    confidence: float         # 0.0 - 1.0
    anomaly_score: float
    top_features: List[str]   # e.g. ["kurtosis", "rms"]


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