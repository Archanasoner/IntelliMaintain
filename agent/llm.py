"""
LLM wrapper supporting:
1. Google Gemini API (GEMINI_API_KEY)
2. Anthropic API (ANTHROPIC_API_KEY)
3. MOCK Mode (deterministic fallback when no keys are set)

Configurable via environment variables:
- GEMINI_API_KEY
- ANTHROPIC_API_KEY
- IM_MODEL (default: gemini-3.1-flash-lite or gemini-3.8-flash)
- IM_LLM_PROVIDER ("gemini", "anthropic", or "auto")
"""
import os
import time
import json
import re
import socket
from typing import Tuple, Dict, Any, Optional

# Force IPv4 preference on Windows to prevent IPv6 TCP timeout delays
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
CANDIDATE_GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3-flash-preview"]
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"


def call_llm(system: str, user: str) -> Tuple[str, str, str, float]:
    """
    Calls the configured LLM with temperature 0.0 for deterministic outputs.
    Returns: (response_text, provider, model_name, latency_ms)
    """
    preferred_provider = os.getenv("IM_LLM_PROVIDER", "auto").lower()
    gemini_key = os.getenv("GEMINI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    start_time = time.perf_counter()

    # 1. Try Gemini
    if (preferred_provider in ("auto", "gemini")) and gemini_key:
        from google import genai
        from google.genai import types

        model_env = os.getenv("IM_MODEL", DEFAULT_GEMINI_MODEL)
        models_to_try = [model_env] + [m for m in CANDIDATE_GEMINI_MODELS if m != model_env]

        client = genai.Client(
            api_key=gemini_key,
            http_options=types.HttpOptions(timeout=12000),
        )

        for model_name in models_to_try:
            try:
                print(f"[LLM] Synthesizing diagnostic explanation with Gemini ({model_name})...", flush=True)
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=0.0,
                    ),
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                print(f"[LLM] Gemini response received successfully in {elapsed_ms:.0f} ms.", flush=True)
                return (resp.text or "", "gemini", model_name, round(elapsed_ms, 2))
            except Exception as e:
                err_msg = str(e)
                print(f"[LLM Warning] Model '{model_name}' encountered: {err_msg[:120]}...", flush=True)
                if "404" in err_msg or "503" in err_msg or "not found" in err_msg.lower():
                    # Try next candidate model
                    continue
                else:
                    break

    # 2. Try Anthropic
    if (preferred_provider in ("auto", "anthropic")) and anthropic_key:
        try:
            import anthropic

            model_name = os.getenv("IM_MODEL", DEFAULT_ANTHROPIC_MODEL)
            client = anthropic.Anthropic(api_key=anthropic_key)
            resp = client.messages.create(
                model=model_name,
                max_tokens=1500,
                temperature=0.0,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            raw = "".join(b.text for b in resp.content if b.type == "text")
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return (raw, "anthropic", model_name, round(elapsed_ms, 2))
        except Exception as e:
            print(f"[LLM Warning] Anthropic call failed: {e}", flush=True)

    # 3. Fallback to Mock
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return ("", "mock", "deterministic-mock-v1", round(elapsed_ms, 2))


def parse_json(text: str) -> dict:
    """Robustly extract and parse JSON from LLM output."""
    if not text:
        raise ValueError("Empty response string")
    cleaned = text.strip()

    # Remove markdown code blocks if present
    if "```" in cleaned:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()

    # Find enclosing brackets if extraneous text exists
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    return json.loads(cleaned)
