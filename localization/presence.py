"""Room state by distance to the boundary, feature ablation and simulated domain shift."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from simulation import make, FRAMES


def samples(seed, n, stress=False):
    batch = make(seed, n, stress=stress)
    return batch.features.reshape(-1, 11), batch.xy[..., 1].ravel()


def measure(y, p):
    inside = y >= 0
    near = abs(y) <= 0.25
    return {
        k: round(float(v), 4)
        for k, v in {
            "balanced_accuracy": balanced_accuracy_score(inside, p),
            "near_boundary_accuracy": (p[near] == inside[near]).mean(),
            "away_from_boundary_accuracy": (p[~near] == inside[~near]).mean(),
            "false_positive_rate": p[~inside].mean(),
            "inside_recall": p[inside].mean(),
        }.items()
    }


def booster():
    return HistGradientBoostingClassifier(
        max_iter=60, max_leaf_nodes=16, early_stopping=False, random_state=5
    )


def experiment():
    x, y = samples(81, 240)
    test, ty = samples(82, 180)
    stress, sy = samples(83, 180, True)
    results = {"ablation": {"geometry_sign": measure(ty, test[:, 1] >= 0)}}
    for name, cols in [
        ("coordinates", slice(0, 2)),
        ("angles", slice(5, None)),
        ("all", slice(None)),
    ]:
        model = booster().fit(x[:, cols], y >= 0)
        results["ablation"][name] = measure(ty, model.predict(test[:, cols]))
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(24, 12), max_iter=150, random_state=49, tol=0.0005
        ),
    ).fit(x, y >= 0)
    results["ablation"]["mlp"] = measure(ty, mlp.predict(test))
    results["ablation"]["soft_vote"] = measure(
        ty, model.predict_proba(test)[:, 1] + mlp.predict_proba(test)[:, 1] >= 1
    )
    # Compare the same test sessions with a fixed budget of 240 training walks.
    # Separate seeds for each pool. No windows from one session cross partitions.
    results["shift"] = {"source_only": measure(sy, model.predict(stress))}
    pool, py = samples(84, 240, True)
    for count in (6, 24, 60, 240):
        k = count * FRAMES
        features = np.concatenate([pool[:k], x[k:]])
        labels = np.concatenate([py[:k], y[k:]])
        fitted = booster().fit(features, labels >= 0)
        results["shift"][f"target_sessions_{count}"] = measure(
            sy, fitted.predict(stress)
        )
    return results
