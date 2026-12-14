import unittest
import numpy as np
import torch
from simulation import make, intersect, ANCHORS, HZ
from positioning import summary
from crossing import Detector, decode, evaluate, truth, sequences


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = make(66, 60)
        cls.actual = truth(cls.data.xy)

    def test_noiseless_geometry(self):
        rel = self.data.xy[:, :, None, :] - ANCHORS
        points, _ = intersect(np.arctan2(rel[..., 1], rel[..., 0]))
        np.testing.assert_allclose(points, self.data.xy, atol=1e-5)

    def test_label_counts(self):
        self.assertEqual(np.count_nonzero(self.actual), 20)
        np.testing.assert_array_equal(
            self.actual.sum(1),
            np.select([self.data.kind == 0, self.data.kind == 1], [1, -1]),
        )

    def test_correct_session(self):
        metrics, exact = evaluate(self.data, self.actual)
        self.assertTrue(exact.all())
        self.assertEqual(metrics["event_f1"], 1.0)

    def test_inverted_event(self):
        metrics, _ = evaluate(self.data, -self.actual)
        self.assertEqual((metrics["missed"], metrics["extra_alarms"]), (20, 20))

    def test_repeated_alarm(self):
        metrics, _ = evaluate(self.data, self.actual + np.roll(self.actual, 1, axis=1))
        self.assertEqual((metrics["matched"], metrics["extra_alarms"]), (20, 20))
        self.assertEqual(metrics["exact_sessions"], 40)

    def test_deadline_inclusive(self):
        late = np.roll(self.actual, 6, axis=1)
        self.assertEqual(evaluate(self.data, late, 6)[0]["matched"], 20)
        self.assertEqual(evaluate(self.data, late, 5)[0]["matched"], 0)
        self.assertEqual(
            evaluate(self.data, np.roll(self.actual, -1, axis=1), 6)[0]["matched"], 0
        )

    def test_causality(self):
        seq = sequences(self.data)
        for dual in [True, False]:
            model = Detector(dual).eval()
            original = model(seq)
            changed = seq.clone()
            changed[:, :, 24:] = 30
            torch.testing.assert_close(
                original[:, :, :24], model(changed)[:, :, :24], atol=0, rtol=0
            )

    def test_debounce(self):
        events = decode(torch.full((1, 2, 26), 5.0), True, 0.9)
        self.assertEqual(list(np.flatnonzero(events)), [1, 1 + HZ, 1 + 2 * HZ])

    def test_cost_accounting(self):
        x = summary(np.array([[0.1, 0.31, 0.35]]), np.array([[0.5, 0.2, 0.3]]))
        self.assertEqual((x["fixed"], x["broken"], x["net"]), (2, 1, 1))

    def test_reproducible_split(self):
        np.testing.assert_array_equal(self.data.features, make(66, 60).features)
        self.assertFalse(np.array_equal(make(67, 60).features, self.data.features))


if __name__ == "__main__":
    unittest.main()
