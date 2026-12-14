"""Assess synthetic default scores under a shift in utilization."""

import numpy as np
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss


def run():
    rng = np.random.default_rng(57)
    utilization = rng.beta(2, 4, 5000)
    utilization[4000:] = np.minimum(utilization[4000:] + 0.16, 1)
    late = rng.poisson(0.5, len(utilization))
    age_months = rng.integers(1, 120, len(late))
    x = np.c_[utilization, late, age_months]
    y = rng.binomial(
        1,
        expit(
            -3
            + 2.6 * utilization
            + 0.75 * late
            - 0.012 * age_months
            + 1.1 * (utilization > 0.78)
        ),
    )
    report = {}
    for name, model in [
        ("logit", LogisticRegression(max_iter=500)),
        (
            "forest",
            RandomForestClassifier(
                n_estimators=100, min_samples_leaf=30, random_state=3
            ),
        ),
    ]:
        model.fit(x[:4000], y[:4000])
        p = model.predict_proba(x[4000:])[:, 1]
        report[name] = {
            "auc": round(roc_auc_score(y[4000:], p), 3),
            "brier": round(brier_score_loss(y[4000:], p), 4),
            "calibration_gap": round(float(p.mean() - y[4000:].mean()), 4),
        }
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
