"""Stationary-reference calibration and constrained rule proposals for synthetic RF logs."""

import argparse
import json
from urllib.request import Request, urlopen
from pathlib import Path
import numpy as np
from simulation import make, intersect


def circular_step(angle):
    return np.abs(np.angle(np.exp(1j * np.diff(angle, axis=1))))


def calibrate():
    rng = np.random.default_rng(981)
    stationary = rng.uniform(-np.pi, np.pi, (30, 1, 3)) + rng.normal(
        0, 0.048, (30, 120, 3)
    )
    return np.quantile(circular_step(stationary), 0.95, axis=(0, 1))


def observations(seed):
    b = make(seed, 150)
    rng = np.random.default_rng(seed + 1000)
    faulty = rng.random(b.bearings.shape) < 0.04
    faulty[:, 0] = False
    dirty = b.bearings + faulty * rng.choice(
        [-1.0, 1.0], b.bearings.shape
    ) * rng.uniform(0.45, 1.2, b.bearings.shape)
    return dirty, b.xy, faulty


def validate(config):
    if type(config) != dict or set(config) != {"multiplier"}:
        raise ValueError("Only a multiplier is accepted")
    m = config["multiplier"]
    if type(m) not in (int, float) or not np.isfinite(m) or not 0.5 <= m <= 6:
        raise ValueError("Multiplier must be a finite number between 0.5 and 6")
    return float(m)


def clean(data, limits):
    # If a jump is suspicious, hold the last accepted observation for one frame.
    # Require the next frame to pass through to prevent a sensor freeze.
    out = data.copy()
    held = np.zeros_like(data, dtype=bool)
    for i in range(1, data.shape[1]):
        jump = abs(np.angle(np.exp(1j * (data[:, i] - out[:, i - 1]))))
        held[:, i] = (jump > limits) & ~held[:, i - 1]
        out[:, i] = np.where(held[:, i], out[:, i - 1], data[:, i])
    return out, held


def measure(batch, limits=None):
    data, truth, defect = batch
    if limits is None:
        restored, held = data, np.zeros_like(data, bool)
    else:
        restored, held = clean(data, limits)
    distance = np.linalg.norm(intersect(restored)[0] - truth, axis=2)
    return {
        k: round(float(v), 5)
        for k, v in {
            "p50_m": np.median(distance),
            "p90_m": np.quantile(distance, 0.9),
            "held_fraction": held.mean(),
            "injected_recall": held[defect].mean(),
            "clean_held_fraction": held[~defect].mean(),
        }.items()
    }


def assess(candidate, base):
    if candidate["p90_m"] >= base["p90_m"] or candidate["p50_m"] > base["p50_m"] + 0.01:
        return "fail"
    if candidate["clean_held_fraction"] > 0.025:
        return "warn"
    return "pass"


def propose_local(floors, profile, model):
    payload = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
        "prompt": "Suggest one threshold for abrupt angle jumps. Return only JSON with one numeric field multiplier between 0.5 and 6 applied to per-sensor stationary p95 steps. Stationary steps and moving p99, radians: "
        + json.dumps([floors.tolist(), profile]),
    }
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        config = json.loads(json.load(response)["response"])
    return validate(config)


def experiment(model=None):
    floors = calibrate()
    dev = observations(310)
    profile = np.quantile(circular_step(dev[0]), 0.99, axis=(0, 1)).round(4).tolist()
    base = measure(dev)
    rules = json.loads(Path(__file__).with_name("rules.json").read_text())
    candidates = {name: validate(cfg) for name, cfg in rules.items()}
    if model:
        candidates["local_model"] = propose_local(floors, profile, model)
    audit = {}
    for name, m in candidates.items():
        metrics = measure(dev, floors * m)
        audit[name] = {"multiplier": m, "status": assess(metrics, base), **metrics}
    passed = [name for name, record in audit.items() if record["status"] == "pass"]
    chosen = min(passed, key=lambda name: audit[name]["p90_m"]) if passed else None
    # The untouched test set is used only after the recommendation is frozen.
    test = observations(311)
    before = measure(test)
    after = measure(test, floors * candidates[chosen]) if chosen else before
    return {
        "calibration_radians": floors.round(5).tolist(),
        "dev_p99_radians": profile,
        "dev_raw": base,
        "validation": audit,
        "candidate_for_review": chosen,
        "test_raw": before,
        "test_selected": after,
        "test_status": assess(after, before),
        "automatic_deployment": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional local Ollama model name")
    print(json.dumps(experiment(parser.parse_args().model), indent=2))
