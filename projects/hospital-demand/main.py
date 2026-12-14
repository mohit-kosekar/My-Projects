"""Compare three demand forecasts at expanding weekly cutoffs."""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet


def run():
    rng = np.random.default_rng(290)
    t = np.arange(280)
    rate = 80 + 0.12 * t + 16 * np.cos(2 * np.pi * t / 7)
    df = pd.DataFrame(
        {"ds": pd.date_range("2023-01-01", periods=len(t)), "y": rng.poisson(rate)}
    )
    errors = {name: [] for name in ["seasonal_naive", "arima", "prophet"]}
    for cutoff in range(252, 280, 7):
        train = df.iloc[:cutoff]
        test = df.iloc[cutoff : cutoff + 7]
        ar = ARIMA(
            train.y, order=(1, 0, 0), seasonal_order=(1, 0, 0, 7), trend="ct"
        ).fit()
        model = Prophet(
            weekly_seasonality=True,
            daily_seasonality=False,
            yearly_seasonality=False,
            uncertainty_samples=0,
        )
        model.fit(train, seed=2)
        forecasts = [
            train.y.values[-7:],
            ar.forecast(7).values,
            model.predict(test[["ds"]]).yhat.values,
        ]
        for key, pred in zip(errors, forecasts):
            errors[key].extend(abs(pred - test.y.values))
    return {
        "horizon_days": 7,
        "folds": 4,
        "mae": {k: round(float(np.mean(v)), 2) for k, v in errors.items()},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
