"""Checks the Gemini key and connection.  Run from the repository root:  python -m agent.check_gemini"""
from agent.llm import api_key, call_llm, parse_json
from agent.prompts import SYSTEM_PROMPT, build_c0_prompt


def main():
    if not api_key():
        raise SystemExit("NO KEY. Create a file called .env in the project folder with this line:\n"
                         "GEMINI_API_KEY=your_key\nGet a key at https://aistudio.google.com/apikey")
    print("Key found. Asking Gemini for a short test report...")
    answer = call_llm(SYSTEM_PROMPT, build_c0_prompt("Is this bearing healthy?", {"rms": 0.07, "kurtosis": 2.9}, 1730.0))
    if not answer.text:
        raise SystemExit(f"FAILED: {answer.error}")
    print(f"WORKING: {answer.model} answered in {answer.latency_ms / 1000:.1f} s\n"
          f"Diagnosis: {parse_json(answer.text)['diagnosis']}")


if __name__ == "__main__":
    main()
