"""DS 7200: predict yellow taxi duration from information available at pickup."""
import json
import os
import time
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, functions as F

ROOT = Path(os.environ.get("TAXI_PROJECT", Path.cwd()))
BASE = Path(os.environ.get("TAXI_DATA_DIR", ROOT / "data"))
RUN = ROOT / "work" / "fitted"
RESULTS = ROOT / "outputs" / "metrics"
SEED = 7200
MODELS = ["LR", "RF", "GBT"]
NUMERIC = ["pickup_longitude", "pickup_latitude", "dropoff_longitude",
           "dropoff_latitude", "haversine_km", "hour_sin", "hour_cos",
           "is_weekend", "is_rush_hour", "passenger_count_invalid", "passengers"]
spark = SparkSession.builder.appName("DS7200-taxi-duration").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
RUN.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def save_json(name, value):
    path = RESULTS / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)
    print("Saved", path.name, flush=True)


def read_split(split):
    return (spark.read.parquet(str(BASE / split))
            .withColumn("weekday", F.col("pickup_day_of_week").cast("string")))


def pipeline_for(name):
    # All three methods see the same signals. Hour is cyclic; weekday and vendor are nominal.
    impute = Imputer(strategy="median", inputCols=["passenger_count"],
                     outputCols=["passengers"])
    index = StringIndexer(inputCols=["weekday", "vendor_id"],
                          outputCols=["day_idx", "vendor_idx"], handleInvalid="keep")
    encode = OneHotEncoder(inputCols=["day_idx", "vendor_idx"],
                           outputCols=["day_vec", "vendor_vec"])
    assemble = VectorAssembler(inputCols=NUMERIC + ["day_vec", "vendor_vec"],
                               outputCol="features")
    options = dict(featuresCol="features", labelCol="duration_min")
    if name == "LR":
        estimator = LinearRegression(**options, standardization=True, solver="l-bfgs", maxIter=100)
        grid = ParamGridBuilder().addGrid(estimator.regParam, [0.01, 0.1])
    elif name == "RF":
        estimator = RandomForestRegressor(**options, seed=SEED, subsamplingRate=0.7)
        grid = (ParamGridBuilder().addGrid(estimator.maxDepth, [5, 8])
                .addGrid(estimator.numTrees, [12, 24]))
    else:
        estimator = GBTRegressor(**options, seed=SEED, subsamplingRate=0.7, stepSize=0.1)
        grid = (ParamGridBuilder().addGrid(estimator.maxDepth, [3, 5])
                .addGrid(estimator.maxIter, [12, 24]))
    return Pipeline(stages=[impute, index, encode, assemble, estimator]), grid.build()


def metrics(predictions):
    err = F.col("prediction") - F.col("duration_min")
    row = predictions.agg(
        F.count("*").alias("n"), F.count(err).alias("scored"),
        F.avg(F.abs(err)).alias("MAE"), F.sqrt(F.avg(err * err)).alias("RMSE"),
        (1 - F.avg(err * err) / F.var_pop("duration_min")).alias("R2"),
        F.avg(err).alias("bias"), F.percentile_approx(F.abs(err), [0.5, 0.9], 10000)
        .alias("absolute_error_p50_p90")).first().asDict()
    assert row["n"] == row["scored"]
    return row


def train_model(name):
    full = read_split("train")
    # A salted hash produces a repeatable ~5% sample in every month independent of input ordering.
    def bucket(salt, modulus):
        return F.pmod(F.xxhash64("pickup_month", "record_id", F.lit(SEED), F.lit(salt)), F.lit(modulus))
    sample = (full.where(bucket("sample", 10000) < 500)
              .withColumn("fold", bucket("fold", 3).cast("int")).cache())
    counts = [r.asDict() for r in sample.groupBy("pickup_month", "fold").count()
              .orderBy("pickup_month", "fold").collect()]
    pipe, grid = pipeline_for(name)
    evaluator = RegressionEvaluator(labelCol="duration_min", metricName="mae")
    # Time a representative pilot fit on the actual tuning sample.
    start = time.monotonic()
    pilot = pipe.fit(sample, grid[0])
    pilot_s = time.monotonic() - start
    del pilot
    print(name, "pilot seconds", pilot_s, flush=True)
    save_json(name + "_pilot", {"fit_seconds": pilot_s, "sample_counts": counts})
    start = time.monotonic()
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                        numFolds=3, foldCol="fold", seed=SEED, parallelism=1).fit(sample)
    cv_s = time.monotonic() - start
    cv_rows = [{"params": {p.name: v for p, v in config.items()}, "cv_mae": mean,
                "fold_sd": sd} for config, mean, sd in zip(grid, cv.avgMetrics, cv.stdMetrics)]
    best = min(range(len(grid)), key=lambda i: cv.avgMetrics[i])
    save_json(name + "_cv", {"grid": cv_rows, "best_index": best, "cv_seconds": cv_s})
    sample.unpersist(blocking=True)
    start = time.monotonic()
    model = pipe.fit(full, grid[best])
    fit_s = time.monotonic() - start
    model.write().overwrite().save(str(RUN / name))
    start = time.monotonic()
    scores = metrics(model.transform(read_split("validation")))
    assert scores["n"] == 6913448
    save_json(name + "_validation", {"model": name, "params": cv_rows[best]["params"],
              "pilot_seconds": pilot_s, "cv_seconds": cv_s, "full_fit_seconds": fit_s,
              "validation_seconds": time.monotonic() - start, "validation": scores,
              "spark_version": spark.version, "master": spark.sparkContext.master})


def final_evaluation():
    # Freeze the choice using validation alone before opening the test directory.
    rows = [json.loads((RESULTS / (n + "_validation.json")).read_text()) for n in MODELS]
    champion = min(rows, key=lambda r: r["validation"]["MAE"])
    name = champion["model"]
    save_json("selection", {"champion": name, "metric": "validation MAE", "params": champion["params"]})
    start = time.monotonic()
    model = PipelineModel.load(str(RUN / name))
    preds = (model.transform(read_split("test"))
             .select("pickup_hour", "pickup_day_of_week", "haversine_km", "duration_min", "prediction")
             .withColumn("error", F.col("prediction") - F.col("duration_min")).cache())
    scores = metrics(preds)
    assert scores["n"] == 6910413
    distance = (F.when(F.col("haversine_km") < 2, "0-2")
                .when(F.col("haversine_km") < 5, "2-5")
                .when(F.col("haversine_km") < 10, "5-10")
                .when(F.col("haversine_km") < 20, "10-20").otherwise("20+"))
    groups = {}
    for column in ["pickup_hour", "pickup_day_of_week", "distance_km"]:
        grouped = (preds.withColumn("distance_km", distance).groupBy(column)
                   .agg(F.count("*").alias("n"), F.avg(F.abs("error")).alias("MAE"),
                        F.avg("error").alias("bias"),
                        F.sqrt(F.avg(F.col("error")**2)).alias("RMSE")).orderBy(column))
        groups[column] = [r.asDict() for r in grouped.collect()]
        assert sum(r["n"] for r in groups[column]) == scores["n"]
    save_json("test", {"champion": name, "test": scores, "groups": groups,
                       "evaluation_seconds": time.monotonic() - start})
    preds.unpersist()


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "test":
        final_evaluation()
        from figures import plot_results
        plot_results(RESULTS)
    else:
        train_model(sys.argv[1])
    spark.stop()
