"""Build a zone and shift scorecard from synthetic delivery events."""

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd


def scorecard():
    rng = np.random.default_rng(98)
    zone = rng.choice(["Central", "West", "East"], 3000)
    peak = rng.choice(["dinner", "lunch"], len(zone))
    prep = rng.gamma(4, 3, len(zone)) + 7 * ((zone == "West") & (peak == "dinner"))
    travel = rng.gamma(5, 3, len(zone)) + 5 * (zone == "East")
    data = pd.DataFrame(
        {"zone": zone, "shift": peak, "prep": prep, "travel": travel, "promised": 35}
    )
    with sqlite3.connect(":memory:") as db:
        data.to_sql("orders", db, index=False)
        return pd.read_sql_query(
            Path(__file__).with_name("scorecard.sql").read_text(), db
        )


def run():
    df = scorecard()
    return {
        "orders": int(df.orders.sum()),
        "highest_late_rate": df.iloc[0].to_dict(),
        "lowest_late_rate": df.iloc[-1].to_dict(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
