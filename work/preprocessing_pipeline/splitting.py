"""Create and verify monthly train, validation, and test splits, then save them as Parquet."""
from functools import reduce
from pyspark import StorageLevel
from pyspark.sql import functions as F
from .common import small_rows


def split_months(spark, cfg, log):
    source = spark.read.parquet(cfg["output_dir"] + "/cleaned").persist(StorageLevel.MEMORY_AND_DISK)
    with log.timed("read_cleaned_and_month_counts"):
        month_counts = small_rows(source.groupBy("pickup_month").count().orderBy("pickup_month"))
        if not month_counts:
            raise ValueError("Cleaned dataset is empty")
    names = ("train", "validation", "test")
    parts = {name: [] for name in names}
    with log.timed("random_split_each_month_and_materialize"):
        for item in month_counts:
            month = item["pickup_month"]
            # Keep row order stable for repeatable splits with the same configuration.
            monthly = (source.filter(F.col("pickup_month") == month)
                       .repartition(cfg["shuffle_partitions"], "record_id")
                       .sortWithinPartitions("record_id").persist(StorageLevel.MEMORY_AND_DISK))
            monthly.count()
            for name, frame in zip(names, monthly.randomSplit([0.70, 0.15, 0.15], seed=cfg["seed"])):
                materialized = frame.persist(StorageLevel.MEMORY_AND_DISK)
                materialized.count()
                parts[name].append(materialized)
            monthly.unpersist()
        splits = {name: reduce(lambda a, b: a.unionByName(b), frames).persist(StorageLevel.MEMORY_AND_DISK)
                  for name, frames in parts.items()}
        for frame in splits.values():
            frame.count()
        for frames in parts.values():
            for frame in frames:
                frame.unpersist()
    with log.timed("verify_split_sizes_coverage_and_disjointness"):
        tagged = reduce(lambda a, b: a.unionByName(b), [
            frame.select("record_id", "pickup_month").withColumn("split", F.lit(name))
            for name, frame in splits.items()])
        counts = small_rows(tagged.groupBy("pickup_month", "split").count().orderBy("pickup_month", "split"))
        totals = {r["pickup_month"]: r["count"] for r in month_counts}
        targets = dict(zip(names, [0.70, 0.15, 0.15]))
        for row in counts:
            row["fraction_within_month"] = row["count"] / totals[row["pickup_month"]]
            row["target_fraction"] = targets[row["split"]]
        for month, n in totals.items():
            monthly = [r for r in counts if r["pickup_month"] == month]
            assert sum(r["count"] for r in monthly) == n, f"Lost rows in {month}"
            if {r["split"] for r in monthly} != set(names):
                raise ValueError(f"{month}: a split is empty; increase sample size")
            # Allow sampling variation around 70/15/15.
            for row in monthly:
                tolerance = max(0.03, 5 * (targets[row["split"]] * (1 - targets[row["split"]]) / n) ** 0.5)
                if abs(row["fraction_within_month"] - targets[row["split"]]) > tolerance:
                    raise AssertionError(f"Unexpected split ratio: {row}")
        # Each ID must appear exactly once across the three splits.
        assert tagged.groupBy("record_id").count().filter("count != 1").limit(1).count() == 0
        assert tagged.count() == source.count()
        assert source.select("record_id").join(tagged.select("record_id"), "record_id", "left_anti").limit(1).count() == 0
        log.data["monthly_split_counts"] = counts
        log.data["split_totals"] = small_rows(tagged.groupBy("split").count())
        log.data["verification"] = "All IDs unique, no overlap, complete coverage, every month represented"
    with log.timed("write_splits_parquet"):
        for name, frame in splits.items():
            (frame.repartition(cfg["output_partitions"]).write.mode(cfg["write_mode"])
             .partitionBy("pickup_month").parquet(cfg["output_dir"] + "/splits/" + name))
            frame.unpersist()
    source.unpersist()
    log.save()
    return counts
