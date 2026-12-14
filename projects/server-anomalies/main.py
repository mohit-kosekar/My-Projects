"""Detect joint anomalies even when individual resource readings look plausible."""

import numpy as np
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import precision_score, recall_score


def run():
    rng = np.random.default_rng(78)
    load = rng.normal(size=(6000, 1))
    x = (
        load * np.array([7.0, 8.0, 10.0])
        + rng.normal(size=(6000, 3)) * 2
        + [52, 60, 110]
    )
    train, cal, test = np.split(x, [3000, 4000])
    bad = rng.random(len(test)) < 0.04
    test[bad, 1] += rng.uniform(7, 19, bad.sum())
    normal = EmpiricalCovariance().fit(train)

    def marginal(z):
        return np.abs((z - train.mean(0)) / train.std(0)).max(1)

    report = {}
    for name, score in [("max_z", marginal), ("mahalanobis", normal.mahalanobis)]:
        limit = np.quantile(score(cal), 0.99)
        flagged = score(test) > limit
        report[name] = {
            "precision": round(precision_score(bad, flagged), 3),
            "recall": round(recall_score(bad, flagged), 3),
            "false_alerts": int((~bad & flagged).sum()),
        }
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
