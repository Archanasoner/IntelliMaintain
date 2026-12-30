"""Run from the repository root:  python -m unittest discover tests"""
import runpy
import unittest
from unittest import mock

import numpy as np

import agent.tools as tools
from agent.orchestrator import run_agent
from ml.edge_detector import process_edge_window
from ml.envelope import check_fault_tones
from ml.stream_feeder import DEFAULT_SAMPLES_DIR, load_vibration_series

FREQS = tools.fault_frequency_calc(1797)


def windows(name):
    x, fs = load_vibration_series(DEFAULT_SAMPLES_DIR / name)
    return [x[i:i + 2048] for i in range(0, len(x) - 2047, 512)], fs


def diagnose(window, fs, question="Diagnose condition.", config="C5"):
    feats = process_edge_window(window, fs=fs).features
    return run_agent(question=question, features=feats, rpm=1797, config=config, signal=window, fs=fs)


class DiagnosisTests(unittest.TestCase):
    def test_model_loads(self):
        self.assertIsNone(tools.ML_LOAD_ERROR)

    def test_fault_tone_check_on_every_sample_window(self):
        for name, expected in [("outer_race_fault.csv", "outer_race"),
                               ("inner_race_fault.csv", "inner_race"),
                               ("normal_baseline.csv", None)]:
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
        ws, fs = windows("outer_race_fault.csv")
        res = diagnose(ws[0], fs)
        self.assertIn("outer raceway", res.diagnosis.diagnosis)
        self.assertTrue(any("CONFLICT" in w for w in res.trace.warnings_or_conflicts))

    def test_answer_ignores_words_in_the_question(self):
        ws, fs = windows("inner_race_fault.csv")
        for q in ("Channel A-104 outer race BPFO", "normal college feed", "ball cage"):
            self.assertIn("inner raceway", diagnose(ws[0], fs, q).diagnosis.diagnosis)

    def test_missing_model_is_reported(self):
        ws, fs = windows("inner_race_fault.csv")
        with mock.patch.object(tools, "real_ml_classify", None):
            res = diagnose(ws[0], fs)
        self.assertTrue(any("Random Forest model not used" in w for w in res.trace.warnings_or_conflicts))

    def test_final_fault_is_recorded(self):
        ws, fs = windows("outer_race_fault.csv")
        self.assertEqual(diagnose(ws[0], fs).trace.fault_class, "outer_race")
        self.assertIsNone(diagnose(ws[0], fs, config="C1").trace.fault_class)

    def test_h4_script_reports_no_result_without_an_llm(self):
        with mock.patch("agent.llm.call_llm", return_value=("", "mock", "none", 0.0)):
            with self.assertRaises(SystemExit) as stop:
                runpy.run_module("agent.test_stress_h4")
        self.assertIn("NO RESULT", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
