"""Estimate room occupancy using noisy bearings from a simulated BLE array."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def bearings(seed, walks, noise=0.62):
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, 32)
    enters = rng.random((walks, 1)) < 0.5
    # Positive y is inside. A hallway pass can graze the threshold.
    crossing = 1.6 * t + rng.normal(0, 0.2, (walks, 1))
    passing = -rng.uniform(0.15, 1.15, (walks, 1)) - 0.55 * t**2
    y = np.where(enters, crossing, passing)
    theta = np.arctan2(y, 2.6)
    sensors = np.arange(5)

    def steering(angle):
        return np.exp(1j * np.pi * np.sin(angle[..., None]) * sensors)

    # One dominant path and a weaker coherent reflection, 12 snapshots per frame.
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (*theta.shape, 1)))
    channel = steering(theta) + 0.42 * phase * steering(-theta + 0.25)
    shape = (*theta.shape, 5, 12)
    iq = channel[..., None] * np.exp(
        1j * rng.uniform(0, 2 * np.pi, (*theta.shape, 1, 12))
    )
    iq += noise * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    cov = iq @ iq.conj().swapaxes(-1, -2) / 12
    # Single-source MUSIC. Minimizing the noise projection is equivalent
    # to maximizing the projection onto the dominant eigenvector.
    signal = np.linalg.eigh(cov)[1][..., -1]
    grid = np.linspace(-0.95, 0.95, 97)
    estimate = grid[np.abs(signal.conj() @ steering(grid).T).argmax(-1)]
    return estimate, y > 0


def features(angle):
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(angle, ((0, 0), (5, 0)), mode="edge"), 6, axis=1
    )
    return np.stack(
        [angle, history.mean(2), history.std(2), angle - history[:, :, 0]], axis=-1
    ).reshape(-1, 4)


def evaluate(y, pred):
    passes = ~y.any(1)
    return {
        "frame_f1": round(float(f1_score(y.ravel(), pred.ravel())), 4),
        "false_entries": int(pred[passes].any(1).sum()),
        "hallway_passes": int(passes.sum()),
        "missed_entries": int((y.any(1) & ~(pred & y).any(1)).sum()),
    }


def run():
    a, y = bearings(10, 180)
    model = LogisticRegression(C=10).fit(features(a), y.ravel())
    test, truth = bearings(20, 100, 0.78)
    pred = model.predict(features(test)).reshape(truth.shape)
    return {
        "instantaneous": evaluate(truth, test > 0),
        "causal_window": evaluate(truth, pred),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
