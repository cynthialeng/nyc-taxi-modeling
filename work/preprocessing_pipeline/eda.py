"""Summarize training data in Spark and plot duration, distance, time, and pickup density."""
from pathlib import Path
from pyspark import StorageLevel
from pyspark.sql import functions as F
from .common import small_rows

def training_aggregates(spark, cfg, log):
    train = spark.read.parquet(cfg["output_dir"] + "/splits/train").persist(StorageLevel.MEMORY_AND_DISK)
    with log.timed("training_summary_statistics"):
        n = train.count()
        if not n:
            raise ValueError("Empty training set")
        log.data["training_rows"] = n
        log.data["numeric_summary"] = small_rows(train.select("duration_min", "haversine_km", "passenger_count")
            .summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "95%", "99%", "max"), 12)
        log.data["passenger_nulls"] = train.filter(F.col("passenger_count").isNull()).count()
        summaries = {c: small_rows(train.groupBy(c).agg(
            F.count("*").alias("n"), F.avg("duration_min").alias("mean_duration_min"),
            F.expr("percentile_approx(duration_min, 0.5, 10000)").alias("median_duration_min"))
            .orderBy(c), 1000) for c in ["passenger_count", "vendor_id", "pickup_month"]}
        log.data["category_summaries"] = summaries
    train.createOrReplaceTempView("training_trips")
    with log.timed("spark_eda_aggregations"):
        histogram = spark.sql("""
            SELECT CAST(floor(duration_min / 2) * 2 AS INT) AS bin_start_min, count(*) AS n
            FROM training_trips GROUP BY 1 ORDER BY 1
        """)
        distance = (train.withColumn("distance_bin_km", (F.floor("haversine_km") * 1.0))
            .groupBy("distance_bin_km").agg(F.count("*").alias("n"),
                F.avg("duration_min").alias("mean_duration_min"),
                F.expr("percentile_approx(duration_min, array(0.25,0.5,0.75),10000)").alias("quantiles"))
            .orderBy("distance_bin_km"))
        heatmap = spark.sql("""
            SELECT pickup_hour, pickup_day_of_week, count(*) AS n, avg(duration_min) AS mean_duration_min
            FROM training_trips GROUP BY pickup_hour, pickup_day_of_week
        """)
        # Distance bins: 0–1, 1–2, 2–5, 5–10, 10–20, and 20+ km.
        bin_id = (F.when(F.col("haversine_km") < 1, 0).when(F.col("haversine_km") < 2, 1)
                  .when(F.col("haversine_km") < 5, 2).when(F.col("haversine_km") < 10, 3)
                  .when(F.col("haversine_km") < 20, 4).otherwise(5))
        rush = (train.withColumn("distance_bin", bin_id).groupBy("distance_bin", "is_rush_hour")
                .agg(F.count("*").alias("n"), F.avg("duration_min").alias("mean_duration_min"),
                     F.expr("percentile_approx(duration_min,0.5,10000)").alias("median_duration_min"))
                .orderBy("distance_bin", "is_rush_hour"))
        # Count pickups on a 0.002-degree grid.
        geo = (train.withColumn("lon_bin", F.floor(F.col("pickup_longitude") / 0.002) * 0.002)
               .withColumn("lat_bin", F.floor(F.col("pickup_latitude") / 0.002) * 0.002)
               .groupBy("lon_bin", "lat_bin").count())
        aggregates = {"duration_histogram": small_rows(histogram, 1000),
                      "distance_duration": small_rows(distance, 1000),
                      "hour_day_heatmap": small_rows(heatmap, 168),
                      "rush_distance": small_rows(rush, 12),
                      "pickup_density": small_rows(geo, 100000)}
        # Sample and cap the points sent to the scatterplot.
        aggregates["scatter_sample"] = small_rows(train.select("haversine_km", "duration_min")
            .sample(False, cfg["plot_sample_fraction"], cfg["seed"]).limit(cfg["plot_max_rows"]), cfg["plot_max_rows"])
    train.unpersist()
    log.data["plot_data_row_counts"] = {k: len(v) for k, v in aggregates.items()}
    # Save the aggregates so the plots can be reproduced.
    log.data["aggregates"] = {k: v for k, v in aggregates.items() if k != "scatter_sample"}
    log.save()
    return aggregates, summaries


def plot_eda(aggregates, cfg):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import LogNorm
    sns.set_theme(style="whitegrid")
    dest = Path(cfg["output_dir"]) / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    figures = {}

    fig, ax = plt.subplots(figsize=(9, 5))
    d = pd.DataFrame(aggregates["duration_histogram"])
    ax.bar(d.bin_start_min, d.n / 1e6, width=2, align="edge")
    ax.set(xlabel="Trip duration (minutes)", ylabel="Training trip (millions)", title="Training trip durations")
    figures["01_duration_histogram"] = fig

    fig, ax = plt.subplots(figsize=(9, 5))
    d = pd.DataFrame(aggregates["distance_duration"])

    if aggregates["scatter_sample"]:
        s = pd.DataFrame(aggregates["scatter_sample"])
        s = s.sample(n=min(2000, len(s)), random_state=42)

        ax.scatter(s.haversine_km, s.duration_min,
                   s=6, alpha=0.15, color="gray",
                   edgecolors="none", zorder=1,
                   label="Sampled trips")

    d = d[d.n >= 20].copy()

    if not d.empty:
        q = np.asarray(d["quantiles"].to_list())
        x = d.distance_bin_km.to_numpy() + 0.5

        ax.plot(x, q[:, 1],
                color="#3675B5",
                linewidth=2.5,
                zorder=3,
                label="Median duration")

        ax.fill_between(x, q[:, 0], q[:, 2],
                        color="#5389CB",
                        alpha=0.19,
                        linewidth=0,
                        zorder=2,
                        label="25th–75th percentiles")

    ax.set(
        xlabel="Haversine distance (km)",
        ylabel="Trip duration (min)",
        title="Trip Duration vs. Distance",
        xlim=(0, None),
        ylim=(0, None)
    )

    ax.grid(False, axis="x")
    ax.grid(True, axis="y", alpha=0.25)
    sns.despine(ax=ax)
    ax.legend(loc="upper left", frameon=False)

    figures["02_distance_duration"] = fig

    fig, ax = plt.subplots(figsize=(10, 7))
    d = pd.DataFrame(aggregates["hour_day_heatmap"])
    grid = d.pivot(index="pickup_hour", columns="pickup_day_of_week", values="mean_duration_min")
    grid = grid.reindex(index=range(24), columns=range(1, 8))
    sns.heatmap(grid, ax=ax, cmap="YlOrRd", cbar_kws={"label": "Average duration (minutes)"},
                xticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set(xlabel="Pickup day", ylabel="Pickup hour", title="Training duration by pickup hour and weekday")
    figures["03_hour_day_heatmap"] = fig

    fig, ax = plt.subplots(figsize=(10, 5))
    d = pd.DataFrame(aggregates["rush_distance"])
    for value, label in [(0, "Non-rush hour"), (1, "Weekday rush hour")]:
        series = d[d.is_rush_hour == value].set_index("distance_bin").reindex(range(6))
        ax.plot(range(6), series.mean_duration_min, marker="o", label=label)
    ax.set_xticks(range(6), ["0–1", "1–2", "2–5", "5–10", "10–20", "20+ km"])
    ax.set(xlabel="Haversine distance bins (km)", ylabel="Average duration (minutes)", title="Rush hour and distance (observational)")
    ax.legend()
    figures["04_rush_hour_by_distance"] = fig

    fig, ax = plt.subplots(figsize=(9, 7))
    d = pd.DataFrame(aggregates["pickup_density"])
    points = ax.scatter(d.lon_bin + .001, d.lat_bin + .001, c=d["count"], s=5, cmap="viridis", norm=LogNorm())
    fig.colorbar(points, ax=ax, label="Training pickups per 0.002° grid cell (log scale)")
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Geographic density of training pickups")
    ax.set_aspect(1 / np.cos(np.radians(40.7)))
    figures["05_pickup_density"] = fig

    for name, fig in figures.items():
        fig.tight_layout()
        fig.savefig(dest / f"{name}.png", dpi=160)
    return figures
