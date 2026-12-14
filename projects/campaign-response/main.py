"""Compare response propensity with incremental impact in a randomized experiment."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def run():
    rng = np.random.default_rng(112)
    x = rng.normal(size=(30000, 3))
    sent = rng.integers(0, 2, len(x))
    base = expit(-1.6 + 1.4 * x[:, 0] + 0.2 * x[:, 2])
    impact = (1 - base) * 0.36 * expit(2 * x[:, 1] - 0.8 * x[:, 0])
    y = rng.binomial(1, base + sent * impact)
    train = np.arange(len(x)) < 20000
    scores = []
    for group in [0, 1]:
        ix = train & (sent == group)
        model = LogisticRegression().fit(x[ix], y[ix])
        scores.append(model.predict_proba(x[~train])[:, 1])
    val = y[~train]
    treated = sent[~train] == 1
    report = {}
    for policy, score in [("response", scores[1]), ("uplift", scores[1] - scores[0])]:
        top = score.argsort()[-2000:]
        a = val[top][treated[top]]
        b = val[top][~treated[top]]
        delta = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        report[policy] = {
            "response_rate": round(float(a.mean()), 3),
            "incremental_rate": round(float(delta), 3),
            "standard_error": round(float(se), 3),
        }
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
