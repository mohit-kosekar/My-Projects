"""Rank unusually expensive claims relative to their service category."""

import numpy as np
from sklearn.ensemble import IsolationForest


def run():
    rng = np.random.default_rng(8)
    service = rng.integers(0, 4, 6000)
    amount = np.array([50, 150, 550, 1600])[service] * rng.lognormal(
        0, 0.35, len(service)
    )
    count = rng.poisson(2, len(amount))
    flagged = rng.random(2000) < 0.034
    amount[4000:] *= np.where(flagged, 3.2, 1)
    typical = np.array(
        [np.median(amount[:4000][service[:4000] == i]) for i in range(4)]
    )
    relative = amount / typical[service]
    x = np.c_[np.log(relative), count]
    iso = IsolationForest(random_state=7, n_estimators=100).fit(x[:4000])

    def hits(score):
        return int(flagged[np.argsort(-score)[:50]].sum())

    return {
        "injected": int(flagged.sum()),
        "review_budget": 50,
        "hits_by_raw_cost": hits(amount[4000:]),
        "hits_by_relative_cost": hits(relative[4000:]),
        "hits_by_isolation_forest": hits(-iso.score_samples(x[4000:])),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
