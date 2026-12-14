"""Compare channel allocations on the same converted customer journeys."""

from collections import Counter
import numpy as np


def allocate(paths, rule):
    credit = Counter()
    for path, value in paths:
        if not path or value < 0:
            raise ValueError("Expected a path and nonnegative value")
        weights = {
            "first": [1] + [0] * (len(path) - 1),
            "last": [0] * (len(path) - 1) + [1],
            "linear": [1 / len(path)] * len(path),
            "decay": 2.0 ** np.arange(1 - len(path), 1),
        }[rule]
        for channel, w in zip(path, weights):
            credit[str(channel)] += float(value * w / sum(weights))
    return dict(sorted(credit.items()))


def run():
    rng = np.random.default_rng(30)
    paths = []
    for _ in range(500):
        path = [rng.choice(["search", "social", "video"])]
        if rng.random() < 0.6:
            path.append("email")
        if rng.random() < 0.4:
            path.append("direct")
        paths.append((path, int(rng.integers(10, 200))))
    total = sum(v for _, v in paths)
    result = {"revenue": total}
    for rule in ["first", "last", "linear", "decay"]:
        raw = allocate(paths, rule)
        assert np.isclose(sum(raw.values()), total)
        result[rule] = {k: round(v, 2) for k, v in raw.items()}
    return result


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
