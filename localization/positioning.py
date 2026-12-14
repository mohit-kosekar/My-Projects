"""Evaluate selective residual corrections without reusing test labels for tuning."""

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.multioutput import MultiOutputRegressor

TOL = 0.30


def errors(batch, xy):
    return np.linalg.norm(xy - batch.xy, axis=-1)


def summary(before, after):
    fixed = (before > TOL) & (after <= TOL)
    broken = (before <= TOL) & (after > TOL)
    change = fixed.astype(float) - broken
    rng = np.random.default_rng(456)
    # Each bootstrap draw resamples whole sessions, preserving serial dependence.
    per_walk = change.mean(axis=1)
    draws = rng.choice(per_walk, (1500, len(per_walk))).mean(1)

    def radii(e):
        return np.round(np.quantile(e, [0.5, 0.9, 0.95]), 4).tolist()

    return dict(
        frames=before.size,
        baseline_m=radii(before),
        corrected_m=radii(after),
        fixed=int(fixed.sum()),
        broken=int(broken.sum()),
        net=int(fixed.sum() - broken.sum()),
        net_percentage_points=round(float(100 * change.mean()), 3),
        net_ci95_points=np.round(np.quantile(draws, [0.025, 0.975]) * 100, 3).tolist(),
    )


def flat(x):
    return x.reshape(-1, x.shape[-1])


def fit_residual(train, validate, tests, geometry_only=False):
    def x(batch):
        return flat(batch.geometry if geometry_only else batch.features)

    # Estimate the expected vector correction and the probability the baseline misses.
    params = dict(
        max_iter=65,
        max_leaf_nodes=19,
        min_samples_leaf=40,
        random_state=72,
        early_stopping=False,
    )
    residual = MultiOutputRegressor(HistGradientBoostingRegressor(**params))
    residual.fit(x(train), flat(train.xy - train.geometry))
    gate = HistGradientBoostingClassifier(**params)
    gate.fit(x(train), (errors(train, train.geometry) > TOL).ravel())

    def predict(batch):
        xy = batch.geometry
        correction = residual.predict(x(batch)).reshape(xy.shape)
        probability = gate.predict_proba(x(batch))[:, 1].reshape(xy.shape[:2])
        return probability, errors(batch, xy), errors(batch, xy + correction)

    p, b, c = predict(validate)
    candidates = np.linspace(0, 1, 21)

    def utility(t):
        return int((np.where(p >= t, c, b) <= TOL).sum() - (b <= TOL).sum())

    threshold = max(candidates, key=lambda t: (utility(t), t))
    report = {"threshold": round(float(threshold), 3), "radius_m": TOL}
    for name, batch in tests.items():
        prob, before, corrected = predict(batch)
        after = np.where(prob >= threshold, corrected, before)
        report[name] = summary(before, after)
        report[name]["override_fraction"] = round(float((prob >= threshold).mean()), 4)
    return report
