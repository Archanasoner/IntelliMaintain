"""
Google Gemini connection for the optional LLM reports.

Put your key in a file called .env in the project folder (git ignores it):
    GEMINI_API_KEY=your_key
    IM_MODEL=gemini-3.8-flash      # optional, to try another model first

Test the connection with:  python -m agent.check_gemini
"""
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Dict, NamedTuple

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Stable models, tried in this order. The free quota is counted per model, so a busy one is skipped.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
TIMEOUT_MS = 40_000

# Use IPv4: some networks announce IPv6 but drop it, which makes every call hang
_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, *args, **kwargs):
    return _getaddrinfo(host, port, socket.AF_INET, *args, **kwargs)


class LLMResult(NamedTuple):
    text: str                 # "" when no model answered
    provider: str             # "gemini" or "none"
    model: str
    latency_ms: float
    error: str = ""           # why there is no answer


class ReportFields(BaseModel):
    """The answer format Gemini must follow."""
    diagnosis: str
    sensor_evidence: str
    recommended_actions: str
    uncertainty: str
    human_should_verify: str


def api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return key.strip().strip("'\"")


def _explain(error: Exception) -> str:
    """A short reason a person can act on. Never includes the key."""
    code = getattr(error, "code", None)
    text = str(error)
    if code in (401, 403) or "API key" in text or "API_KEY" in text:
        return "Google rejected the API key. Create a new one at https://aistudio.google.com/apikey"
    if code == 429:
        return "free quota used up; wait a minute, or until tomorrow if it was the daily limit"
    if code == 404:
        return "model not available to this key"
    if code and code >= 500:
        return "Google's server is busy; try again shortly"
    if code:
        return f"Google returned error {code}"
    if "timed out" in text.lower() or "timeout" in type(error).__name__.lower():
        return "no answer in time"
    return f"could not connect ({type(error).__name__})"


def call_llm(system: str, user: str) -> LLMResult:
    """Asks Gemini for a JSON report. Never raises: check `text` and `error`."""
    start = time.perf_counter()
    elapsed = lambda: round((time.perf_counter() - start) * 1000.0, 2)
    key = api_key()
    if not key:
        return LLMResult("", "none", "none", 0.0, "no GEMINI_API_KEY found in the .env file")

    from google import genai
    from google.genai import types

    first = os.getenv("IM_MODEL", "").strip()
    models = ([first] if first else []) + [m for m in GEMINI_MODELS if m != first]
    reasons = []
    socket.getaddrinfo = _ipv4_getaddrinfo
    try:
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
        config = types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                             response_mime_type="application/json", response_schema=ReportFields)
        for model in models:
            try:
                text = client.models.generate_content(model=model, contents=user, config=config).text or ""
                parse_json(text)
                return LLMResult(text, "gemini", model, elapsed())
            except ValueError:
                reasons.append(f"{model}: the answer was empty or not in the requested format")
            except Exception as e:
                reasons.append(f"{model}: {_explain(e)}")
                if getattr(e, "code", None) not in (404, 429, 500, 502, 503, 504):
                    break  # another model would fail the same way
    finally:
        socket.getaddrinfo = _getaddrinfo
    return LLMResult("", "none", "none", elapsed(), "; ".join(reasons))


def parse_json(text: str) -> Dict[str, str]:
    """Reads the report from an LLM answer. Raises ValueError if it is not usable."""
    cleaned = (text or "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the answer")
    data = json.loads(cleaned[start:end + 1])
    report = {}
    for field in ReportFields.model_fields:
        value = data.get(field)
        if isinstance(value, list):
            value = "\n".join(f"{i}. {re.sub(r'^[0-9]+[.)] *', '', str(v))}" for i, v in enumerate(value, 1))
        if not value or not str(value).strip():
            raise ValueError(f"'{field}' is missing")
        report[field] = str(value).strip()
    return report
