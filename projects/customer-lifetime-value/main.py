"""Predict next-six-month gross margin from four months of activity."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


def run():
    rng = np.random.default_rng(52)
    intensity = rng.gamma(1.5, 1.6, (3500, 1))
    lifetime = rng.geometric(1 / (5 + intensity * 3))
    orders = rng.poisson(intensity, (3500, 10)) * (np.arange(10) < lifetime)
    margin = orders * rng.uniform(5, 20, orders.shape)
    past = orders[:, :4]
    recency = np.argmax(np.c_[past[:, ::-1] > 0, np.ones(len(past))], axis=1)
    x = np.c_[recency, past.sum(1), margin[:, :4].sum(1), past[:, -1]]
    y = margin[:, 4:].sum(1)
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_leaf_nodes=10, random_state=3
    )
    model.fit(x[:2800], y[:2800])
    pred = model.predict(x[2800:])
    actual = y[2800:]
    return {
        "horizon_months": 6,
        "constant_median_mae": round(
            mean_absolute_error(actual, np.full_like(actual, np.median(y[:2800]))), 2
        ),
        "rfm_mae": round(mean_absolute_error(actual, pred), 2),
        "test_accounts": len(actual),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
