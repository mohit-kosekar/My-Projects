"""Behavioral tests for the core suite. No network, accounts or services required."""

import unittest, runpy, json, sys, importlib.util
from pathlib import Path
from unittest.mock import patch
import numpy as np
from run import PROJECTS, EXTRA, run


def source(key):
    return runpy.run_path(str(PROJECTS[key]))


class PortfolioTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(PROJECTS), 18)
        for path in PROJECTS.values():
            self.assertTrue(path.with_name("README.md").exists())
            self.assertTrue(json.loads(path.with_name("results.json").read_text()))

    def test_all_core_experiments(self):
        for name in sorted(PROJECTS.keys() - EXTRA):
            with self.subTest(project=name):
                result = run(name)
                self.assertTrue(json.dumps(result, allow_nan=False))
                self.assertEqual(
                    set(result),
                    set(
                        json.loads(PROJECTS[name].with_name("results.json").read_text())
                    ),
                )

    def test_ble_no_temporal_leakage(self):
        features = source("ble-room-presence")["features"]
        x = np.arange(16, dtype=float).reshape(2, 8)
        before = features(x)
        x[0, 6:] = -55
        after = features(x)
        np.testing.assert_allclose(before[:6], after[:6])
        np.testing.assert_allclose(before[8:], after[8:])

    def test_ble_event_denominator(self):
        evaluate = source("ble-room-presence")["evaluate"]
        y = np.array([[0, 0], [0, 1], [0, 0]], bool)
        p = np.array([[1, 1], [1, 0], [0, 0]], bool)
        result = evaluate(y, p)
        self.assertEqual((result["false_entries"], result["missed_entries"]), (1, 1))

    def test_survival_no_return_after_churn(self):
        rows = source("telecom-churn-survival")["cohort"](7, 300)
        for (x, y), (later, _) in zip(rows, rows[1:]):
            np.testing.assert_array_equal(x[~y, 0], later[:, 0])

    def test_cox_recovers_effect_directions(self):
        m = source("telecom-churn-survival")
        np.testing.assert_array_equal(
            np.sign(m["fit"](m["cohort"](8, 2000))), [1, 1, -1]
        )

    def test_credit_conservation(self):
        fn = source("marketing-attribution")["allocate"]
        for rule in ["first", "last", "linear", "decay"]:
            result = fn([(["a", "b", "a"], 120), (["c"], 30)], rule)
            self.assertAlmostEqual(sum(result.values()), 150)
        with self.assertRaises(ValueError):
            fn([([], 10)], "first")

    def test_independent_devices_and_late_data(self):
        fn = source("iot-stream-quality")["replay"]
        self.assertEqual(
            fn([("A", 9), ("B", 1), ("A", 9), ("A", 6), ("A", 5)], 3),
            {"accepted": 3, "duplicate": 1, "late": 1},
        )

    def test_retrieval_and_rejection(self):
        bot = source("career-services-rag")["Assistant"]()
        self.assertEqual(bot.answer("CV review")["source"], "resume")
        self.assertIsNone(bot.answer("Space station orbits")["source"])

    def test_generation_cites_source_and_skips_unmatched(self):
        folder = PROJECTS["career-services-rag"].parent
        spec = importlib.util.spec_from_file_location("main", folder / "main.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with patch.dict(sys.modules, {"main": mod}), patch(
            "urllib.request.urlopen"
        ) as mock:
            mock.return_value.__enter__.return_value.read.return_value = (
                b'{"response":"Upload a PDF."}'
            )
            generate = runpy.run_path(str(folder / "generate.py"))["generate"]
            self.assertIsNone(generate("pasta sauce")["source"])
            mock.assert_not_called()
            self.assertEqual(generate("resume review")["source"], "resume")
            mock.assert_called_once()

    def test_unknown_standards(self):
        rank = source("ccss-matching")["rank"]
        self.assertEqual(rank("thermodynamics"), [])
        with self.assertRaises(ValueError):
            rank("story", 0)

    def test_delivery_counts(self):
        frame = source("delivery-analytics")["scorecard"]()
        self.assertEqual(frame.orders.sum(), 3000)
        self.assertTrue(frame.late_rate.between(0, 1).all())
        self.assertTrue(frame.late_rate.is_monotonic_decreasing)

    def test_optional_suites(self):
        import os

        if os.getenv("FULL_SUITE") != "1":
            self.skipTest("Set FULL_SUITE=1 for optional dependencies")
        self.assertLess(run("edge-ml-onnx")["max_abs_error"], 1e-5)
        self.assertEqual(run("hospital-demand")["folds"], 4)
        self.assertGreater(run("chronic-risk")["test_cases"], 0)
        nlp = run("clinical-entities")
        self.assertLess(
            nlp["negation_window"]["false_positives"],
            nlp["dictionary"]["false_positives"],
        )
        result = run("gpt2-bert")
        self.assertLess(
            result["gpt2_training_loss"][1], result["gpt2_training_loss"][0]
        )
