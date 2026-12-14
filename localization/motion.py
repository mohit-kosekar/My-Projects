"""Measure smoothing lag as well as error using a constant-velocity Kalman filter."""

import numpy as np
from simulation import HZ


def kalman(points, gate=None):
    """Independent x and y positions and velocities. Gate by normalized innovation."""
    dt = 1 / HZ
    transition = np.eye(4)
    transition[:2, 2:] = dt * np.eye(2)
    observation = np.eye(2, 4)
    process = np.diag([0.002, 0.002, 0.08, 0.08])
    noise = 0.09 * np.eye(2)
    state = np.r_[points[0], 0.0, 0.0]
    p = np.diag([0.09, 0.09, 1.0, 1.0])
    estimates = [points[0]]
    for z in points[1:]:
        state = transition @ state
        p = transition @ p @ transition.T + process
        error = z - observation @ state
        s = observation @ p @ observation.T + noise
        distance = error @ np.linalg.solve(s, error)
        if gate is None or distance <= gate:
            k = np.linalg.solve(s, observation @ p).T
            state = state + k @ error
            m = np.eye(4) - k @ observation
            p = m @ p @ m.T + k @ noise @ k.T
        estimates.append(state[:2])
    return np.array(estimates)


def experiment():
    rng = np.random.default_rng(744)
    times = np.arange(120) / HZ
    # Three seconds at rest, six in motion and three more at rest.
    pos = np.clip(times - 3, 0, 6) - 3
    truth = np.stack([np.zeros_like(pos), pos], axis=1)
    obs = truth + rng.normal(0, 0.25, (80, len(times), 2))
    spikes = rng.random(obs.shape[:2]) < 0.035
    spikes[:, :1] = False
    obs[spikes] += rng.normal(0, 2.1, (spikes.sum(), 2))
    trailing = np.lib.stride_tricks.sliding_window_view(
        np.pad(obs, ((0, 0), (4, 0), (0, 0)), mode="edge"), 5, axis=1
    ).mean(-1)
    result = {}
    for name, paths in [
        ("raw", obs),
        ("mean_5", trailing),
        ("kalman", np.array([kalman(z) for z in obs])),
        ("gated", np.array([kalman(z, 13.82) for z in obs])),
    ]:
        distance = np.linalg.norm(paths - truth, axis=-1)
        # Positive lag from sign change on a 1 m/s straight segment.
        crossed = paths[:, 30:90, 1] >= 0
        arrived = crossed.any(axis=1)
        offsets = (crossed[arrived].argmax(1) - 30) / HZ
        result[name] = {
            "rmse_m": round(float(np.sqrt(np.mean(distance**2))), 4),
            "rest_jitter_m": round(float(paths[:, 5:30].std(axis=1).mean()), 4),
            "median_first_crossing_offset_s": (
                round(float(np.median(offsets)), 3) if arrived.any() else None
            ),
            "missed": int((~arrived).sum()),
        }
    return result
