"""Regression tests for signal, timing and validation assumptions."""

import io
import json
import unittest
from unittest.mock import patch
from pathlib import Path
from hashlib import sha256
import numpy as np

from array_benchmark import ARRAY, peaks, steering
from evaluation import radius_summary, score_events
from motion import kalman
from presence import measure
from quality import assess, circular_step, clean, propose_local, validate
from studies import STUDIES


class StudyTests(unittest.TestCase):
    def test_exact_grid_angle(self):
        a = steering([30], ARRAY)
        cov = a[:, :, None] * a[:, None, :].conj()
        for method in ["bartlett", "music", "smoothed"]:
            self.assertEqual(peaks(cov, method)[0], 30)

    def test_causal_filter(self):
        track = np.array([[1.0, 2.0], [2.0, 3.0], [2.0, 4.0], [8.0, 8.0]])
        np.testing.assert_allclose(kalman(track, 13.82)[:3], kalman(track[:3], 13.82))

    def test_wrap_and_recovery(self):
        signal = np.deg2rad(np.array([[[179.0], [-179.0], [0.0], [1.0]]]))
        self.assertAlmostEqual(circular_step(signal)[0, 0, 0], np.deg2rad(2))
        corrected, held = clean(signal, 0.2)
        np.testing.assert_array_equal(held.ravel(), [False, False, True, False])
        self.assertEqual(corrected[0, 3, 0], signal[0, 3, 0])

    def test_threshold_schema(self):
        for cfg in [
            {},
            {"multiplier": 1, "extra": 3},
            *[{"multiplier": m} for m in [True, None, "1", np.nan, np.inf, 0, 7]],
        ]:
            with self.assertRaises(ValueError):
                validate(cfg)

    def test_local_suggestion(self):
        with patch(
            "quality.urlopen",
            return_value=io.BytesIO(
                json.dumps({"response": json.dumps({"multiplier": 1.6})}).encode()
            ),
        ) as mock:
            self.assertEqual(propose_local(np.array([0.3]), [0.2], "example"), 1.6)
            self.assertEqual(
                mock.call_args.args[0].full_url, "http://127.0.0.1:11434/api/generate"
            )

    def test_clean_data_cost(self):
        base = dict(p50_m=0.2, p90_m=0.8)
        record = dict(p50_m=0.2, p90_m=0.6, clean_held_fraction=0.01)
        self.assertEqual(assess(record, base), "pass")
        self.assertEqual(assess(dict(record, clean_held_fraction=0.03), base), "warn")
        self.assertEqual(assess(dict(record, p50_m=0.22), base), "fail")

    def test_alarm_matching(self):
        scored = score_events(
            [(1, 1), (1.3, 1), (2, -1), (3, 1)],
            [(0.9, 1), (1.3, 1), (1.5, 1), (1.5, 1), (2, 1), (3.55, 1)],
            0.5,
        )
        self.assertEqual(
            (scored["matched"], scored["extra"], scored["missed"]), (2, 4, 2)
        )
        np.testing.assert_allclose(scored["delay_s"], [0.3, 0.2])
        with self.assertRaises(ValueError):
            score_events([(1, 0)], [], 0.5)

    def test_radius(self):
        self.assertEqual(radius_summary([[0, 0]], [[3, 4]])["p90"], 5)
        for bad in [[], [[0]], [[np.nan, 1]]]:
            with self.assertRaises(ValueError):
                radius_summary([[1, 0]], bad)

    def test_boundary_includes_quarter_meter(self):
        result = measure(np.array([-0.25, 0.25, -0.3, 0.3]), np.array([1, 0, 0, 1]))
        self.assertEqual(result["near_boundary_accuracy"], 0)
        self.assertEqual(result["away_from_boundary_accuracy"], 1)

    def test_archived_study_inputs(self):
        root = Path(__file__).resolve().parents[1]
        for key, files in STUDIES.items():
            data = json.loads((root / "results" / (key + ".json")).read_text())
            for filename in files + ["studies.py", "requirements.txt"]:
                content = (root / filename).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(
                    sha256(content).hexdigest(),
                    data["inputs_sha256"][filename],
                    filename,
                )
