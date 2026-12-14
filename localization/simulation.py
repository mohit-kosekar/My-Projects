"""Three virtual bearing sensors, one threshold and independent trajectory draws."""

from dataclasses import dataclass
import numpy as np

HZ = 10
FRAMES = 60
ANCHORS = np.array([[-3.5, -2.8], [3.2, -2.4], [1.2, 3.8]])
KINDS = ("enter", "exit", "pass", "stop", "reverse", "inside")


@dataclass
class Batch:
    kind: np.ndarray
    xy: np.ndarray
    bearings: np.ndarray
    geometry: np.ndarray
    features: np.ndarray


def intersect(angles):
    """Least-squares intersection of bearing lines. No true positions used."""
    normals = np.stack((-np.sin(angles), np.cos(angles)), axis=-1)
    rhs = (normals * ANCHORS).sum(-1)
    trans = normals.swapaxes(-2, -1)
    xy = np.linalg.solve(trans @ normals + 1e-6 * np.eye(2), trans @ rhs[..., None])[
        ..., 0
    ]
    discrepancy = (normals * xy[..., None, :]).sum(-1) - rhs
    return xy, discrepancy


def make(seed, n, stress=False):
    rng = np.random.default_rng(seed)
    # Balance six motion categories. Randomize start, speed, closest approach and timing.
    kind = rng.permutation(np.arange(n) % 6)

    def uniform(a, b):
        return rng.uniform(a, b, (n, 1))

    t = np.arange(FRAMES) / HZ - uniform(1.9, 4.1)
    speed = uniform(0.45, 1.25)
    clearance = uniform(0.06, 0.65)
    side = uniform(-0.4, 0.4)
    x = side + uniform(-0.26, 0.26) * t
    y = np.select(
        [kind[:, None] == i for i in range(5)],
        [
            speed * t,
            -speed * t,
            -clearance + 0.04 * np.sin(t),
            -clearance + speed * np.minimum(t, 0),
            -clearance - speed * np.abs(t),
        ],
        default=clearance + 0.04 * np.cos(t),
    )
    x = np.where(np.isin(kind, [2, 5])[:, None], side + speed * t, x)
    xy = np.stack([np.clip(x, -2.3, 2.3), np.clip(y, -2.3, 2.3)], axis=-1)
    delta = xy[:, :, None, :] - ANCHORS
    theta = np.arctan2(delta[..., 1], delta[..., 0])
    # Smooth angle-dependent distortion, session offsets and intermittent reflection bursts.
    bias = 0.066 * np.cos(2 * theta) + np.array([0.035, -0.025, 0.045])
    offsets = rng.normal(0, 0.025 if stress else 0.012, (n, 1, 3))
    jitter = rng.normal(0, 0.085 if stress else 0.048, theta.shape)
    bursts = rng.random(theta.shape) < (0.035 if stress else 0.012)
    spike = bursts * rng.normal(0, 0.27, theta.shape)
    angles = theta + bias + offsets + jitter + spike
    base, miss = intersect(angles)
    features = np.concatenate([base, miss, np.sin(angles), np.cos(angles)], axis=-1)
    return Batch(kind, xy, angles, base, features.astype("float32"))
