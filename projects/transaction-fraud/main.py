"""Measure detection at a fixed review capacity on chronological transactions."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy.special import expit


def run():
    rng = np.random.default_rng(25)
    n = 20000
    spend = rng.lognormal(3.6, 1, n)
    velocity = rng.poisson(2, n)
    new = rng.binomial(1, 0.15, n)
    distance = rng.exponential(10, n)
    risk = (
        -7.7
        + 0.4 * velocity
        + 1.8 * new
        + np.log1p(spend) * 0.35
        + 2.8 * ((distance > 20) & (new == 1))
    )
    y = rng.binomial(1, expit(risk))
    x = np.c_[np.log1p(spend), velocity, new, distance]
    report = {"test_positives": int(y[15000:].sum()), "review_budget": 50}
    for name, model in [
        ("logit", LogisticRegression(max_iter=500)),
        (
            "forest",
            RandomForestClassifier(
                random_state=2, n_estimators=80, min_samples_leaf=15
            ),
        ),
    ]:
        model.fit(x[:15000], y[:15000])
        p = model.predict_proba(x[15000:])[:, 1]
        found = int(y[15000:][np.argsort(-p)[:50]].sum())
        report[name] = {
            "average_precision": round(average_precision_score(y[15000:], p), 3),
            "flagged_positives": found,
            "precision_at_50": found / 50,
        }
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
