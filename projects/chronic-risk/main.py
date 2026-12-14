"""Evaluate two gradient boosters at a fixed review budget on fictional data."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit


def run():
    rng = np.random.default_rng(66)
    visits = rng.poisson(2, 4500)
    marker = rng.normal(size=len(visits))
    history = rng.binomial(1, 0.22, len(visits))
    x = np.c_[visits, marker, history, rng.normal(size=len(visits))]
    y = rng.binomial(
        1,
        expit(
            -4
            + 0.38 * visits
            + 1.2 * history
            + 0.9 * marker
            + 0.7 * (marker > 1) * history
        ),
    )
    result = {"test_cases": int(y[3500:].sum())}
    for name, model in [
        (
            "lightgbm",
            LGBMClassifier(
                n_estimators=60, num_leaves=8, verbosity=-1, n_jobs=1, random_state=1
            ),
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.1,
                n_jobs=1,
                random_state=1,
            ),
        ),
    ]:
        model.fit(x[:3500], y[:3500])
        p = model.predict_proba(x[3500:])[:, 1]
        result[name] = {
            "average_precision": round(average_precision_score(y[3500:], p), 3),
            "brier_score": round(brier_score_loss(y[3500:], p), 4),
            "positives_in_top_100": int(y[3500:][p.argsort()[-100:]].sum()),
        }
    return result


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
