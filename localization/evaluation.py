"""One-to-one, direction-aware matching for repeated events and uncertainty estimates."""

from collections import deque
import numpy as np


def score_events(expected, observed, deadline):
    """Rows contain (time in seconds, signed direction). Match oldest eligible event first."""
    if not np.isfinite(deadline) or deadline < 0:
        raise ValueError("Invalid deadline")
    queues = {1: deque(), -1: deque()}
    for t, direction in sorted(expected):
        if direction not in queues or not np.isfinite(t):
            raise ValueError("Invalid event")
        queues[direction].append(t)
    delays = []
    for t, direction in sorted(observed):
        if direction not in queues or not np.isfinite(t):
            raise ValueError("Invalid alarm")
        q = queues[direction]
        while q and q[0] + deadline + 1e-9 < t:
            q.popleft()
        if q and q[0] <= t:
            delays.append(t - q.popleft())
    return {
        "matched": len(delays),
        "extra": len(observed) - len(delays),
        "missed": len(expected) - len(delays),
        "delay_s": delays,
    }


def radius_summary(true, estimate):
    true, estimate = np.asarray(true), np.asarray(estimate)
    if (
        true.shape != estimate.shape
        or true.ndim != 2
        or true.shape[1] != 2
        or len(true) == 0
    ):
        raise ValueError("Expected two nonempty arrays of shape (N,2)")
    distance = np.linalg.norm(true - estimate, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("Invalid coordinates")
    return dict(
        zip(["p50", "p90", "p95"], np.quantile(distance, [0.50, 0.90, 0.95]).tolist())
    )


def experiment():
    rng = np.random.default_rng(731)
    # A deadline sensitivity check on a stand-alone replay, independent of the TCN.
    sessions = []
    for _ in range(180):
        truth = [(1.0, 1), (3.0, -1), (4.5, 1)]
        pred = [
            (t + rng.normal(0.28, 0.17), d) for t, d in truth if rng.random() > 0.06
        ]
        if rng.random() < 0.1:
            pred.append((1.4, 1))
        sessions.append((truth, pred))
    indices = rng.integers(0, len(sessions), size=(1000, len(sessions)))
    results = {}
    for deadline in (0.1, 0.3, 0.6, 1.0):
        counts = np.array(
            [
                [score_events(a, b, deadline)["matched"], len(a) + len(b)]
                for a, b in sessions
            ]
        )
        tp, denom = counts.sum(0)
        samples = counts[indices].sum(1)
        f1 = 2 * samples[:, 0] / samples[:, 1]
        results[str(deadline)] = {
            "event_f1": round(float(2 * tp / denom), 4),
            "interval": np.quantile(f1, [0.025, 0.975]).round(4).tolist(),
        }
    return results
