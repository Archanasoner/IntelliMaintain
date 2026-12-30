"""
Builds docs/IntelliMaintain_Project_Documentation.pdf. All results are read from the saved result
files, so the document always matches the code.

Run from the repository root (needs: pip install reportlab):  python docs/generate_project_pdf.py
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "IntelliMaintain_Project_Documentation.pdf"
NAVY = colors.HexColor("#1E3A5F")

base = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=base["Normal"], fontSize=10.5, leading=15, spaceAfter=6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.5, leading=12.5, spaceAfter=0)
HEAD = ParagraphStyle("head", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=base["Heading1"], fontSize=15, textColor=NAVY, spaceBefore=12, spaceAfter=6)
TITLE = ParagraphStyle("title", parent=base["Title"], fontSize=20, leading=25, textColor=NAVY, alignment=0)


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def pct(x):
    return f"{100 * x:.1f}%"


def table(rows, widths):
    data = [[Paragraph(str(c), HEAD if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def bullets(items):
    return [Paragraph(f"• {i}", ParagraphStyle("b", parent=BODY, leftIndent=12, firstLineIndent=-10, spaceAfter=3)) for i in items]


def main():
    ml = load("ml/results/metrics.json")
    ab = load("eval/results/ablation_cwru.json")
    rt = load("eval/results/retrieval_manuals.json")
    gem = load("eval/results/h4_gemini_reviewed.json")["summary"]
    without, with_ = gem["without_safeguard"], gem["with_safeguard"]
    cross, leak, h4 = ml["cross_load"], ml["random_split_LEAKS"], ab["h4_error_propagation"]
    low, high = rt["hybrid_minus_dense_mrr_95ci"]
    gain = rt["hybrid"]["mrr@3"] - rt["dense"]["mrr@3"]

    s = [Paragraph("IntelliMaintain: An Evidence-Grounded AI Copilot for Industrial Predictive Maintenance", TITLE),
         Paragraph("B.Tech final-year project, batch 26PB58, Department of CSE, M S Ramaiah University of Applied Sciences. "
                   "Guide: Ms. Shona M. Team: Pranjal H Muchandi (ML), Kavin M (RAG), Archana G Soner (agent), "
                   "Guru Raghav K K (evaluation and app).", BODY),
         Paragraph("What it does", H1),
         Paragraph("The system reads a vibration signal from a motor bearing, identifies the likely fault, checks that against "
                   "the fault frequencies in the signal, and recommends maintenance steps copied from published bearing "
                   "manuals with page citations. A person makes the final decision.", BODY)]

    s += [Paragraph("How it works", H1), table([
        ["Step", "Method"],
        ["1. Classify", "Random Forest (200 trees) on 12 features: RMS, kurtosis, skewness, crest factor and energy in 8 FFT bands"],
        ["2. Calculate", "Fault frequencies of the SKF 6205-2RS bearing from shaft speed (BPFO, BPFI, BSF, FTF)"],
        ["3. Check", "Envelope spectrum of the signal. If it clearly shows a different fault, it overrides the classifier"],
        ["4. Retrieve", "BM25 and TF-IDF hybrid search over published manuals"],
        ["5. Report", "Fixed local rules by default; Gemini is optional"]], [3, 14])]

    s += [Paragraph("Data sources", H1)] + bullets([
        "Signals: Case Western Reserve University (CWRU) Bearing Data Center, 48 kHz drive-end recordings. We use 40 recordings: "
        "healthy, inner race, outer race and ball faults of 0.007, 0.014 and 0.021 inch, at motor loads of 0 to 3 HP.",
        "SKF, Bearing damage and failure analysis.", "NSK, New Bearing Doctor.",
        "NASA Technical Memorandum 108491, Bearing Defect Signature Analysis (1995)."])

    s += [Paragraph("Result 1: fault classification", H1),
          Paragraph(f"Trained on 0-2 HP and tested on unseen 3 HP recordings, the classifier labels <b>{pct(cross['accuracy'])}</b> of "
                    f"windows correctly (macro F1 {cross['macro_f1']:.3f}, {cross['test_size']} windows). A random split gives "
                    f"{pct(leak['accuracy'])}, but neighbouring windows overlap, so that figure is inflated and should not be quoted.", BODY),
          table([["3 HP recording", "Windows correct"]] + [[k, pct(v)] for k, v in cross["accuracy_by_recording"].items()], [9, 4])]

    rows = [["Configuration", "Names a fault", "Correct condition", "Actions citing a retrieved page"]]
    names = {"C0": "C0: summary only", "C1": "C1: dense retrieval", "C2": "C2: hybrid retrieval", "C3": "C3: classifier",
             "C4": "C4: classifier + dense", "C5": "C5: full system"}
    for c, r in ab["ablation"].items():
        named = r["named_a_condition"] > 0
        rows.append([names[c], "Yes" if named else "No, by design", pct(r["accuracy"]) if named else "-", pct(r["actions_citing_retrieved_page"])])
    s += [Paragraph("Result 2: C0 to C5 comparison", H1),
          Paragraph(f"{ab['ablation']['C5']['segments']} segments of 0.2 seconds from {ab['ablation']['C5']['recordings']} unseen 3 HP recordings, "
                    "using the local rule engine. Retrieval adds sourced actions; it does not change classification accuracy.", BODY),
          table(rows, [5, 3.5, 3.5, 5])]

    s += [Paragraph("Result 3: what happens when the classifier is wrong (H4)", H1),
          Paragraph(f"We forced {h4['C5']['wrong_labels_injected']} wrong labels. Without the signal check (C4), {pct(h4['C4']['propagated'])} reached "
                    f"the final answer. With it (C5), {pct(h4['C5']['corrected'])} were corrected and {pct(h4['C5']['propagated'])} still reached the "
                    f"answer. False conflicts on correct labels: {pct(h4['C5']['false_conflicts_on_correct_labels'])}. The check works only when "
                    "the fault produces a clear repeating impact in the signal.", BODY)]

    s += [Paragraph("Result 4: wrong labels given to Gemini (H4)", H1),
          Paragraph(f"We gave Gemini {without['wrong_labels']} wrong labels on three unseen recordings with a measurable fault frequency. "
                    "Without the safeguard it was told to trust the classifier. With it, it was told to cross-check the label "
                    "against the measured frequency.", BODY),
          table([["", "Without safeguard", "With safeguard"],
                 ["Diagnosis correct despite the wrong label", f"{without['diagnosis_correct']} of {without['wrong_labels']}", f"{with_['diagnosis_correct']} of {with_['wrong_labels']}"],
                 ["Conflicting frequency pointed out", f"{without['conflict_noted']} of {without['wrong_labels']}", f"{with_['conflict_noted']} of {with_['wrong_labels']}"],
                 ["Correct labels kept (control)", f"{without['correct_labels_kept']} of {without['correct_labels']}", f"{with_['correct_labels_kept']} of {with_['correct_labels']}"]], [8, 4.5, 4.5]),
          Spacer(1, 6),
          Paragraph("This is a small test on easy recordings, and the version without the safeguard was told to trust the label, "
                    "which favours the safeguard. 22 of 24 answers came from gemini-3.5-flash-lite.", BODY)]

    s += [Paragraph("Result 5: finding the right manual page (H2)", H1),
          table([["Method", "Hit@1", "Hit@3", "MRR@3"]] + [
              [n, pct(rt[m]["hit@1"]), pct(rt[m]["hit@3"]), f"{rt[m]['mrr@3']:.3f}"]
              for m, n in [("dense", "Dense (TF-IDF)"), ("bm25", "BM25"), ("hybrid", "Hybrid (used in the app)"),
                           ("embed", "BGE embeddings"), ("hybrid_embed", "Hybrid with BGE")] if m in rt], [7, 3, 3, 3]),
          Spacer(1, 6),
          Paragraph(f"{rt['n_queries']} questions. Hybrid minus dense: {gain:+.3f} MRR, 95% interval {low:.3f} to {high:.3f}. "
                    "This is suggestive, not proof that hybrid search is better.", BODY)]

    s += [Paragraph("Limits", H1)] + bullets([
        "CWRU uses the same bearings at every load, so a new machine would be harder than our test.",
        "The model works only for 48 kHz signals from this test rig, and its confidence values are not calibrated.",
        "The alarm limits for kurtosis and RMS are project settings, not values from an ISO standard.",
        "Gemini was tested only on 12 cases (Result 4). The overall quality of its explanations has not been measured.",
        "The retrieval questions, page labels and Gemini scores were prepared with an AI assistant and need checking by the team.",
        "The dashboard is a demonstration. It is not connected to a plant or a maintenance system."])

    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="IntelliMaintain Project Documentation").build(s)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
