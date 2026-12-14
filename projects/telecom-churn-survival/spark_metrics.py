"""Independently reproduce decile capture in Spark, using weekly windows."""

from pyspark.sql import SparkSession, Window, functions as F
from main import cohort, fit


def calculate(spark):
    beta = fit(cohort(40, 4000))
    scored = [
        (week, i, float(score), int(event))
        for week, (x, y) in enumerate(cohort(80, 2400, 0.1))
        for i, (score, event) in enumerate(zip(x @ beta, y))
    ]
    df = spark.createDataFrame(scored, ["week", "position", "score", "event"])
    w = Window.partitionBy("week")
    ranked = df.withColumn(
        "rn", F.row_number().over(w.orderBy(F.desc("score"), "position"))
    ).withColumn("k", F.floor(F.count("*").over(w) / 10))
    by_week = ranked.groupBy("week").agg(
        F.sum("event").alias("events"),
        F.sum(F.when(F.col("rn") <= F.col("k"), F.col("event")).otherwise(0)).alias(
            "hits"
        ),
        (F.avg("event") * F.max("k")).alias("expected"),
    )
    return (
        by_week.agg(
            F.sum("events").alias("events"),
            F.sum("hits").alias("hits"),
            (F.sum("hits") / F.sum("expected")).alias("lift"),
        )
        .first()
        .asDict()
    )


if __name__ == "__main__":
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("weekly-churn")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        result = calculate(spark)
        print(result)
        assert result["hits"] == 285 and result["events"] == 901
    finally:
        spark.stop()
