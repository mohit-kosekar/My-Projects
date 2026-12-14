"""Cox model with time-varying covariates, Breslow ties and later-cohort testing."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score


def cohort(seed, n, shift=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    alive = np.ones(n, bool)
    rows = []
    for week in range(12):
        x[:, 1] = 0.7 * x[:, 1] + rng.normal(shift, 0.5, n)
        risk = x[alive].copy()
        intensity = 0.023 * np.exp(risk @ np.array([0.55, 0.85, -0.5]))
        events = rng.random(len(risk)) < -np.expm1(-intensity)
        rows.append((risk, events))
        alive[np.flatnonzero(alive)[events]] = False
    return rows


def fit(rows):
    def loss(beta):
        value = 0.0
        grad = np.zeros_like(beta)
        for x, event in rows:
            scores = x @ beta
            z = logsumexp(scores)
            value += event.sum() * z - scores[event].sum()
            grad += event.sum() * (np.exp(scores - z) @ x) - x[event].sum(0)
        return value, grad

    opt = minimize(loss, np.zeros(3), jac=True, method="BFGS", tol=1e-5)
    if not opt.success and np.linalg.norm(opt.jac) > 1e-3:
        raise RuntimeError(opt.message)
    return opt.x


def run():
    beta = fit(cohort(40, 4000))
    rows = cohort(80, 2400, 0.1)
    # Rank only within each weekly risk set, before seeing that week's outcome.
    hits = total = expected = 0
    auc = []
    for x, y in rows:
        score = x @ beta
        k = len(y) // 10
        hits += int(y[score.argsort()[-k:]].sum())
        total += int(y.sum())
        expected += k * y.mean()
        auc.append(roc_auc_score(y, score))
    return {
        "events": total,
        "top_decile_events": hits,
        "decile_lift": round(float(hits / expected), 3),
        "mean_weekly_auc": round(float(np.mean(auc)), 4),
        "coefficients": beta.round(3).tolist(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
