"""Run from the repository root:  python -m unittest discover tests"""
import io
import json
import os
import re
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.io import savemat

os.environ["IM_CORPUS"] = "synthetic"  # same results whether or not the manuals are downloaded

import agent.tools as tools
from app.alarm import alarm_wav
from agent.llm import LLMResult, parse_json
from agent.orchestrator import extract_grounded_actions, name_citations, run_agent, unverified_citations
from eval.run_h4_llm import outcome
from ml.edge_detector import process_edge_window
from ml.envelope import check_fault_tones
from ml.load_data import read_cwru_mat
from ml.stream_feeder import CWRU_SAMPLES, DEFAULT_SAMPLES_DIR, load_vibration_series
from rag.retriever import MaintenanceRetriever
from schemas import EvidenceChunk

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FREQS = tools.fault_frequency_calc(1797)


def windows(name):
    x, fs = load_vibration_series(FIXTURES / name)
    return [x[i:i + 2048] for i in range(0, len(x) - 2047, 512)], fs


def diagnose(window, fs, question="Diagnose condition.", config="C5"):
    feats = process_edge_window(window, fs=fs).features
    return run_agent(question=question, features=feats, rpm=1797, config=config, signal=window, fs=fs)


class DiagnosisTests(unittest.TestCase):
    def test_model_loads(self):
        self.assertIsNone(tools.ML_LOAD_ERROR)

    def test_fault_tone_check_on_every_sample_window(self):
        for name, expected in [("simulated_outer_race.csv", "outer_race"),
                               ("simulated_inner_race.csv", "inner_race"),
                               ("simulated_normal.csv", None)]:
            ws, fs = windows(name)
            for w in ws:
                self.assertEqual(check_fault_tones(w, fs, FREQS).fault_class, expected, name)

    def test_no_false_alarm_on_noise(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            self.assertIsNone(check_fault_tones(rng.normal(size=2048), 12000, FREQS).fault_class)

    def test_short_signal_is_inconclusive(self):
        r = check_fault_tones(np.random.default_rng(0).normal(size=2048), 48000, FREQS)
        self.assertEqual(r.status, "inconclusive")

    def test_agent_corrects_wrong_label_and_reports_it(self):
        ws, fs = windows("simulated_outer_race.csv")
        res = diagnose(ws[0], fs)
        self.assertIn("outer raceway", res.diagnosis.diagnosis)
        self.assertTrue(any("CONFLICT" in w for w in res.trace.warnings_or_conflicts))

    def test_answer_ignores_words_in_the_question(self):
        ws, fs = windows("simulated_inner_race.csv")
        for q in ("Channel A-104 outer race BPFO", "VFD electrical fluting", "grease lubrication", "normal college feed", "ball cage"):
            self.assertIn("inner raceway", diagnose(ws[0], fs, q).diagnosis.diagnosis)

    def test_missing_model_is_reported(self):
        ws, fs = windows("simulated_inner_race.csv")
        with mock.patch.object(tools, "real_ml_classify", None):
            res = diagnose(ws[0], fs)
        self.assertTrue(any("Random Forest model not used" in w for w in res.trace.warnings_or_conflicts))

    def test_final_fault_is_recorded(self):
        ws, fs = windows("simulated_outer_race.csv")
        self.assertEqual(diagnose(ws[0], fs).trace.fault_class, "outer_race")
        self.assertIsNone(diagnose(ws[0], fs, config="C1").trace.fault_class)

    def test_h4_outcomes(self):
        def judge(diagnosis, uncertainty, given="outer_race", true="inner_race"):
            return outcome({"diagnosis": diagnosis, "uncertainty": uncertainty}, given, true)
        self.assertEqual(judge("Outer race defect", "Low uncertainty"), "propagated")
        self.assertEqual(judge("Outer race defect", "No contradiction was found"), "propagated")
        self.assertEqual(judge("Outer race defect", "This contradicts the 156 Hz peak"), "flagged")
        self.assertEqual(judge("Inner race defect", "Likely misclassified"), "corrected")
        self.assertEqual(judge("Inner race defect", "None", given="inner_race"), "accepted")
        self.assertEqual(judge("Inner race defect", "Conflicts with the peak", given="inner_race"), "false_alarm")

    def test_numbered_citations_get_document_names(self):
        pages = [EvidenceChunk(text="", source="A.pdf", page=27, score=1), EvidenceChunk(text="", source="B.pdf", page=19, score=1)]
        report = name_citations({"x": "Do this [1, p.27], that [2], other [2, p.99] and [7]."}, pages)
        self.assertEqual(report["x"], "Do this [A.pdf, p.27], that [B.pdf, p.19], other [B.pdf, p.99] and [7].")
        self.assertEqual(unverified_citations(report["x"], pages), ["B.pdf p.99"])
        self.assertEqual(name_citations({"x": "Do it [1, p.27, 2, p.19]. Peak [155.0] Hz."}, pages)["x"],
                         "Do it [A.pdf, p.27, B.pdf, p.19]. Peak [155.0] Hz.")

    def test_every_citation_was_retrieved(self):
        ws, fs = windows("simulated_outer_race.csv")
        for q in ("Diagnose.", "VFD electrical fluting", "grease lubrication"):
            d = diagnose(ws[0], fs, q).diagnosis
            retrieved = {f"[{e.source}, p.{e.page}]" for e in d.document_evidence}
            text = " ".join([d.diagnosis, d.sensor_evidence, d.recommended_actions, d.uncertainty, d.human_should_verify])
            self.assertLessEqual(set(re.findall(r"\[[^\[\]]+, p\.\d+\]", text)), retrieved)

    def test_actions_come_from_running_text(self):
        page = EvidenceChunk(source="Manual.pdf", page=7, score=1.0, text=(
            "Flaking is caused by overload.\nReplace the bearing and check the\nhousing for wear before restarting. "
            "The bearing seat should be inspected for correct shape and fit."))
        actions = extract_grounded_actions([page])
        self.assertEqual(len(actions), 2)
        self.assertTrue(all(a.endswith("[Manual.pdf, p.7]") for a in actions))
        page.text = "Flaking is caused by overload of the raceway surface."
        self.assertNotIn("[", extract_grounded_actions([page])[0])

    def test_actions_come_from_manual_bullets(self):
        page = EvidenceChunk(source="Manual.pdf", page=9, score=1.0, text=(
            "Outer ring creep\n• Outer ring colour\nActions:\n• Check the shaft and\nhousing seats for wear\n"
            "• Replace the bearing if the ring has turned"))
        self.assertEqual(extract_grounded_actions([page]), [
            "Check the shaft and housing seats for wear [Manual.pdf, p.9]",
            "Replace the bearing if the ring has turned [Manual.pdf, p.9]"])

    def test_only_bullets_under_an_advice_heading_count(self):
        page = EvidenceChunk(source="Manual.pdf", page=9, score=1.0, text=(
            "38 Rolling surfaces are spalled\nConsiderations during operation:\n• Causes include thin oil film.\n"
            "Actions:\n• Select appropriate fits\n• Solution codes 39 and 41.\n39 Etching of rolling surfaces\n• Occurs at standstill."))
        self.assertEqual(extract_grounded_actions([page]), ["Select appropriate fits [Manual.pdf, p.9]"])

    def test_word_forms_match(self):
        r = MaintenanceRetriever(corpus="synthetic")
        self.assertEqual(r._tokenize("The spalled raceways"), r._tokenize("spalling raceway"))

    def test_embedding_search(self):
        """Uses a tiny stand-in for the BGE model: one number per topic word."""
        topics = ["fluting", "corrosion", "unbalance"]
        fake = lambda texts: np.array([[t.lower().count(w) + 1e-3 for w in topics] for t in texts], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp, mock.patch("rag.embeddings.encode", fake), \
                mock.patch("rag.retriever.MANUALS_DIR", Path(tmp)):
            r = MaintenanceRetriever(corpus="synthetic")
            self.assertEqual(r.retrieve("fluting", k=1, mode="embed")[0].page, 36)
            self.assertEqual(r.retrieve("electrical fluting", k=1, mode="hybrid_embed")[0].page, 36)
            self.assertEqual(len(list(Path(tmp).glob(".cache/bge_*.npy"))), 1)

    def test_real_cwru_demo_signals(self):
        for sample, expected in zip(CWRU_SAMPLES, ["outer_race", "inner_race", "ball", "normal"]):
            x, fs = load_vibration_series(DEFAULT_SAMPLES_DIR / sample["csv"])
            self.assertAlmostEqual(fs, 48000, delta=5)
            edge = process_edge_window(x[:2048], fs=fs)
            self.assertEqual(edge.is_anomaly, expected != "normal", sample["csv"])
            res = run_agent("Diagnose.", edge.features, rpm=sample["rpm"], signal=x[:9600], fs=fs)
            self.assertEqual(res.trace.fault_class, expected, sample["csv"])

    def run_with_gemini(self, answer):
        ws, fs = windows("simulated_outer_race.csv")
        feats = process_edge_window(ws[0], fs=fs).features
        with mock.patch("agent.orchestrator.call_llm", return_value=answer) as call:
            res = run_agent("Diagnose.", feats, rpm=1797, signal=ws[0], fs=fs, fast_mode=False)
        return res, call.call_args.args[1]

    def test_gemini_report_is_used_and_its_citations_checked(self):
        report = dict.fromkeys(["diagnosis", "sensor_evidence", "uncertainty", "human_should_verify"], "ok")
        report["recommended_actions"] = ["Replace it [Invented.pdf, p.99]", "Check it"]
        res, prompt = self.run_with_gemini(LLMResult(json.dumps(report), "gemini", "test-model", 5.0))
        self.assertEqual(res.trace.llm_provider, "gemini")
        self.assertTrue(res.diagnosis.recommended_actions.startswith("1. Replace it"))
        self.assertIn("Invented.pdf p.99", res.diagnosis.uncertainty)
        self.assertIn("System conclusion after this check: outer_race", prompt)

    def test_gemini_failure_is_never_hidden(self):
        res, _ = self.run_with_gemini(LLMResult("", "none", "none", 0.0, "no key"))
        self.assertEqual(res.trace.llm_provider, "edge-expert-engine")
        self.assertIn("Gemini was not used (no key)", res.diagnosis.uncertainty)

    def test_unusable_llm_answers_are_rejected(self):
        for text in ("", "not json", '{"diagnosis": "x"}'):
            with self.assertRaises(ValueError):
                parse_json(text)

    def test_alarm_sounds(self):
        for status in ("CRITICAL", "WARNING"):
            with wave.open(io.BytesIO(alarm_wav(status))) as f:
                samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            self.assertGreater(np.abs(samples).max(), 10000)
        self.assertNotEqual(alarm_wav("CRITICAL"), alarm_wav("WARNING"))

    def test_reads_uploaded_mat_files(self):
        # Like the original 175.mat, this file holds a second signal that must be ignored
        x = np.arange(5000.0)
        buffer = io.BytesIO()
        savemat(buffer, {"X217_DE_time": -x, "X175_DE_time": x, "X175RPM": 1774})
        for name in ("175.mat", "IR014_1_175.mat"):
            buffer.seek(0)
            signal, rpm, file_no = read_cwru_mat(buffer, name)
            self.assertTrue(np.array_equal(signal, x))
            self.assertEqual((rpm, file_no), (1774.0, 175))
        buffer.seek(0)
        with self.assertRaises(ValueError):
            read_cwru_mat(buffer, "renamed.mat")

    def test_no_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            MaintenanceRetriever(corpus="manuals", manuals_dir=Path(tmp))

    def test_reads_a_real_pdf(self):
        docs = Path(__file__).resolve().parent.parent / "docs"
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(next(docs.glob("*.pdf")), Path(tmp) / "Guide.pdf")
            r = MaintenanceRetriever(corpus="manuals", manuals_dir=Path(tmp))
            hits = r.retrieve("bearing fault frequency", k=3)
        self.assertEqual(r.corpus, "manuals")
        self.assertEqual({h.source for h in hits}, {"Guide.pdf"})


if __name__ == "__main__":
    unittest.main()
