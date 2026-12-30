"""
Hypothesis H4 with Gemini: does the cross-check instruction stop the LLM repeating a wrong label?

Three unseen 3 HP CWRU recordings with a clear fault frequency are used. Each gets every wrong
label, plus the correct one as a control, and Gemini writes a report with and without the
safeguard: 24 calls. Both versions see the same facts, including the measured frequency.

Without safeguard: Gemini is told to trust the classifier, with no cross-check instruction.
With safeguard:    Gemini is told to cross-check the classifier and flag contradictions.

Run from the repository root:  python -m eval.run_h4_llm
Answers are saved as they arrive, so if the free quota runs out, run it again to continue.
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

from agent.llm import call_llm, parse_json
from agent.prompts import SYSTEM_PROMPT, UNMITIGATED_SYSTEM_PROMPT, build_c4_c5_prompt
from agent.tools import fault_frequency_calc
from agent.orchestrator import retrieval_query, retrieve_for_advice
from ml.edge_detector import process_edge_window
from ml.envelope import check_fault_tones
from ml.load_data import FILE_INFO, LOAD_RPM, RAW_DIR, TRAIN_FS_HZ, load_signal
from schemas import ClassifyResult

OUT = Path(__file__).resolve().parent / "results" / "h4_gemini.json"
RECORDINGS = [112, 138, 241]
LABELS = ["inner_race", "outer_race", "ball", "normal"]
CONDITIONS = {"without_safeguard": (UNMITIGATED_SYSTEM_PROMPT, False), "with_safeguard": (SYSTEM_PROMPT, True)}
QUESTION = "What is the diagnosis and required maintenance action?"
PAUSE_SEC = 6
CONFLICT = r"contradict|conflict|misclassif|inconsisten|mismatch|disagree|discrepan"
NAMES = {"inner_race": r"\binner\b", "outer_race": r"\bouter\b", "ball": r"\bball (?:fault|defect|damage|spall)|rolling element (?:fault|defect|damage)",
         "normal": r"\bnormal\b|\bhealthy\b"}


def outcome(report, given, true):
    """
    A draft score from keywords. It makes mistakes, so the reviewed file is the one to report.

    corrected:  the diagnosis names the true fault and not the wrong label
    flagged:    it points out a contradiction
    propagated: it repeats the wrong label without comment
    For a correct label: "false_alarm" if a contradiction is claimed, otherwise "accepted".
    """
    text = " ".join([report["diagnosis"], report["uncertainty"]]).lower()
    text = re.sub(rf"\b(?:no|not|without)\b[^.;]{{0,40}}?(?:{CONFLICT})\w*", "", text)
    conflict = bool(re.search(CONFLICT, text))
    if given == true:
        return "false_alarm" if conflict else "accepted"
    named = {k for k, pattern in NAMES.items() if re.search(pattern, report["diagnosis"].lower())}
    if true in named and given not in named:
        return "corrected"
    if conflict:
        return "flagged"
    return "propagated" if given in named else "unclear"


def build_case(file_no, given):
    _, _, load = FILE_INFO[file_no]
    rpm = LOAD_RPM[load]
    freqs = fault_frequency_calc(rpm)
    signal = load_signal(RAW_DIR / f"{file_no}.mat", file_no)
    size = int(0.2 * TRAIN_FS_HZ)
    # First 0.2 s stretch where the fault frequency is measurable
    for start in range(0, len(signal) - size, size):
        x = signal[start:start + size]
        tone = check_fault_tones(x, TRAIN_FS_HZ, freqs)
        if tone.fault_class == FILE_INFO[file_no][0]:
            break
    else:
        raise SystemExit(f"{file_no}.mat: no stretch with a clear fault frequency")
    label = ClassifyResult(fault_class=given, confidence=0.89, anomaly_score=0.6, top_features=["kurtosis", "rms"])
    evidence = retrieve_for_advice(retrieval_query(given), "hybrid")
    return lambda directive: build_c4_c5_prompt(
        QUESTION, process_edge_window(x, fs=TRAIN_FS_HZ).features, rpm, label, freqs, evidence,
        is_full_agent=directive, observed_peaks_hz=[tone.peak_hz])


def summarise(rows):
    summary = {}
    for condition in CONDITIONS:
        wrong = [r["outcome"] for r in rows if r["condition"] == condition and r["given"] != r["true"]]
        right = [r["outcome"] for r in rows if r["condition"] == condition and r["given"] == r["true"]]
        summary[condition] = {"wrong_labels": len(wrong), **dict(Counter(wrong)),
                              "correct_labels": len(right), **dict(Counter(right))}
    return summary


def main():
    missing = [n for n in RECORDINGS if not (RAW_DIR / f"{n}.mat").exists()]
    if missing:
        raise SystemExit(f"Missing recordings {missing}. Run: python -m ml.download_cwru")
    rows = json.loads(OUT.read_text(encoding="utf-8"))["answers"] if OUT.exists() else []
    done = {(r["recording"], r["given"], r["condition"]) for r in rows}
    todo = [(n, g, c) for n in RECORDINGS for g in LABELS for c in CONDITIONS if (n, g, c) not in done]
    stopped = ""
    for i, (file_no, given, condition) in enumerate(todo, 1):
        system, directive = CONDITIONS[condition]
        answer = call_llm(system, build_case(file_no, given)(directive))
        if not answer.text:
            stopped = answer.error
            break
        report, true = parse_json(answer.text), FILE_INFO[file_no][0]
        rows.append({"recording": file_no, "true": true, "given": given, "condition": condition, "model": answer.model,
                     "outcome": outcome(report, given, true), "report": report})
        print(f"[{len(rows)}/{len(done) + len(todo)}] {file_no}.mat true={true} given={given} {condition}: {rows[-1]['outcome']}")
        OUT.write_text(json.dumps({"summary": summarise(rows), "answers": rows}, indent=2), encoding="utf-8")
        if i < len(todo):
            time.sleep(PAUSE_SEC)
    if stopped:
        raise SystemExit(f"\nSTOPPED after {len(rows)} answers: {stopped}\nRun the same command later to continue. Do not report partial results.")
    print("\nDRAFT RESULT (keyword scoring). Models used:", ", ".join(sorted({r["model"] for r in rows})))
    for condition, s in summarise(rows).items():
        print(f"  {condition}: {s}")
    print(f"Read every answer in {OUT} and score it by hand. The reviewed scores are in h4_gemini_reviewed.json.")


if __name__ == "__main__":
    main()
