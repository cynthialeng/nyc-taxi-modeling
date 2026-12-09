"""Combine taxi CSVs, clean invalid trips, create features, and save month-partitioned Parquet."""
import re
from functools import reduce
from pyspark import StorageLevel
from pyspark.sql import functions as F, types as T
from .common import input_files, small_rows

ESSENTIAL = ["pickup_datetime", "dropoff_datetime", "pickup_longitude", "pickup_latitude",
             "dropoff_longitude", "dropoff_latitude"]
COORDINATES = ESSENTIAL[2:]
ALIASES = {"vendorid": "vendor_id", "tpeppickupdatetime": "pickup_datetime",
           "tpepdropoffdatetime": "dropoff_datetime", "pickupdatetime": "pickup_datetime",
           "dropoffdatetime": "dropoff_datetime", "passengercount": "passenger_count"}
for _name in COORDINATES:
    ALIASES[_name.replace("_", "")] = _name


def canonical_name(name):
    key = re.sub(r"[^a-z0-9]", "", name.strip().lstrip("\ufeff").lower())
    return ALIASES.get(key, key)


def read_inputs(spark, cfg, log):
    """Read each CSV as strings, standardize headers, then combine by name."""
    frames, manifest = [], []
    with log.timed("read_headers_and_union_plan"):
        for path in input_files(cfg):
            header = spark.read.option("header", True).option("inferSchema", False).csv(path).columns
            names = [canonical_name(c) for c in header]
            if len(set(names)) != len(names):
                raise ValueError(f"Ambiguous normalized headers in {path}: {header}")
            missing = set(ESSENTIAL) - set(names)
            if missing:
                raise ValueError(f"{path}: missing essential columns {sorted(missing)}; zone IDs cannot substitute for coordinates")
            schema = T.StructType([T.StructField(c, T.StringType()) for c in header] +
                                  [T.StructField("_corrupt_record", T.StringType())])
            frame = (spark.read.schema(schema).option("header", True).option("mode", "PERMISSIVE")
                     .option("columnNameOfCorruptRecord", "_corrupt_record").csv(path))
            frame = frame.toDF(*names, "_corrupt_record").withColumn("_source_file", F.lit(path))
            frames.append(frame)
            manifest.append({"file": path, "original_header": header, "canonical_header": names,
                             "missing_optional": sorted({"vendor_id", "passenger_count"} - set(names))})
        raw = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), frames)
        for c in ("vendor_id", "passenger_count"):
            if c not in raw.columns:
                raw = raw.withColumn(c, F.lit(None).cast("string"))
        raw = raw.sample(False, cfg["sample_fraction"], cfg["seed"]).persist(StorageLevel.MEMORY_AND_DISK)
    log.data["schema_manifest"] = manifest
    log.data["header_differences"] = {
        item["file"]: sorted(set(item["canonical_header"]) ^ set(manifest[0]["canonical_header"]))
        for item in manifest}
    return raw


def normalized_text(column):
    c = F.trim(F.col(column))
    return F.when(c.isNull() | F.lower(c).isin("", "null", "na", "n/a", "nan"), F.lit(None)).otherwise(c)


def parse_records(raw):
    df = raw
    for c in ESSENTIAL + ["passenger_count", "vendor_id"]:
        df = df.withColumn(c, normalized_text(c))
    for c in ("pickup_datetime", "dropoff_datetime"):
        # The source timestamps have no time-zone offset.
        df = df.withColumn(c, F.expr(f"try_cast(`{c}` as timestamp_ntz)"))
    for c in COORDINATES + ["passenger_count"]:
        df = df.withColumn(c, F.expr(f"try_cast(`{c}` as double)"))
        df = df.withColumn(c, F.when(F.isnan(c), None).otherwise(F.col(c)))
    return (df.withColumn("duration_min", F.expr(
        "timestampdiff(SECOND, pickup_datetime, dropoff_datetime) / 60.0").cast("double"))
        .withColumn("pickup_month", F.date_format("pickup_datetime", "yyyy-MM")))


def inspect_raw(raw, log):
    with log.timed("raw_quality_profile"):
        n = raw.count()
        if n == 0:
            raise ValueError("Input sample is empty; increase sample_fraction")
        missing = raw.agg(*[
            F.sum(F.when(normalized_text(c).isNull(), 1).otherwise(0)).alias(c)
            for c in raw.columns if not c.startswith("_")]).first().asDict()
        parsed = parse_records(raw)
        numeric = COORDINATES + ["passenger_count", "duration_min"]
        distributions = parsed.select(*numeric).summary("count", "min", "1%", "25%", "50%", "75%", "99%", "max")
        log.data["sampled_input_count"] = n
        log.data["missing_values_raw"] = missing
        log.data["raw_numeric_distributions"] = small_rows(distributions, 10)
        log.data["source_counts"] = small_rows(raw.groupBy("_source_file").count())
        # Check duration and coordinate problems before filtering.
        log.data["raw_quality_flags"] = parsed.agg(
            F.sum(F.col("_corrupt_record").isNotNull().cast("long")).alias("malformed_csv"),
            F.sum((F.col("duration_min") <= 0).cast("long")).alias("nonpositive_duration"),
            F.sum((F.col("duration_min") > 180).cast("long")).alias("duration_over_180"),
            F.sum((F.col("passenger_count") == 0).cast("long")).alias("zero_passengers"),
            F.sum(reduce(lambda a, b: a | b, [(F.col(c) == 0) for c in COORDINATES]).cast("long")).alias("any_zero_coordinate"),
            *[F.sum(F.col(c).isNull().cast("long")).alias(f"parsed_null_{c}") for c in ESSENTIAL]
        ).first().asDict()
    return n


def clean_records(raw, cfg, log):
    """Track removals at each step. Flag invalid passenger counts and set them to null."""
    counts = []
    previous = log.data["sampled_input_count"] if "sampled_input_count" in log.data else raw.count()
    counts.append({"stage": "sampled_input", "before": previous, "after": previous, "removed": 0})
    current = raw

    def materialize(candidate, stage):
        nonlocal current, previous
        candidate = candidate.persist(StorageLevel.MEMORY_AND_DISK)
        with log.timed(stage):
            n = candidate.count()
        counts.append({"stage": stage, "before": previous, "after": n, "removed": previous - n})
        current.unpersist()
        current, previous = candidate, n

    # Compare full raw rows for duplicates, ignoring the source file.
    identity = sorted(c for c in raw.columns if c not in ("_source_file", "_corrupt_record"))
    with log.timed("raw_duplicate_diagnostic"):
        log.data["exact_duplicate_excess"] = previous - raw.dropDuplicates(identity + ["_corrupt_record"]).count()
    materialize(raw.filter(F.col("_corrupt_record").isNull()), "remove_malformed_csv")
    materialize(current.dropDuplicates(identity), "remove_exact_duplicates")
    # The raw-row hash checks split overlap; do not use it as a predictor.
    typed = parse_records(current.withColumn("record_id", F.sha2(F.to_json(
        F.struct(*[F.col(c) for c in identity]), options={"ignoreNullFields": "false"}), 256)))
    typed = typed.select("record_id", *ESSENTIAL, "duration_min", "pickup_month", "passenger_count", "vendor_id")
    essential_present = reduce(lambda a, b: a & b, [F.col(c).isNotNull() for c in ESSENTIAL])
    materialize(typed.filter(essential_present), "remove_missing_or_unparseable_essential")
    coords_valid = reduce(lambda a, b: a & b, [
        F.col(c).between(*(cfg["longitude_bounds"] if "longitude" in c else cfg["latitude_bounds"]))
        for c in COORDINATES])
    materialize(current.filter(coords_valid), "remove_outside_service_area_coordinates")
    materialize(current.filter(F.col("duration_min").between(cfg["min_duration_min"], cfg["max_duration_min"])),
                "remove_implausible_duration")
    log.data["unexpected_months"] = small_rows(current.filter(~F.col("pickup_month").isin(cfg["expected_months"]))
                                               .groupBy("pickup_month").count())
    materialize(current.filter(F.col("pickup_month").isin(cfg["expected_months"])), "remove_unexpected_pickup_month")
    if previous == 0:
        current.unpersist()
        raise ValueError("No records survived cleaning")
    passenger_valid = (F.col("passenger_count").between(*cfg["passenger_bounds"]) &
                       (F.col("passenger_count") == F.floor("passenger_count")))
    log.data["categorical_and_passenger_repairs"] = current.agg(
        F.sum((~F.coalesce(passenger_valid, F.lit(False))).cast("long")).alias("passenger_set_null"),
        F.sum(F.col("vendor_id").isNull().cast("long")).alias("vendor_missing_to_unknown")
    ).first().asDict()
    repaired = (current.withColumn("passenger_count", F.when(passenger_valid, F.col("passenger_count").cast("int")))
                .withColumn("passenger_count_invalid", (~F.coalesce(passenger_valid, F.lit(False))).cast("int"))
                .withColumn("vendor_id", F.coalesce("vendor_id", F.lit("Unknown"))))
    materialize(repaired, "repair_passenger_and_vendor_no_rows_removed")
    log.data["cleaning_counts"] = counts
    months = [r["pickup_month"] for r in small_rows(current.groupBy("pickup_month").count())]
    log.data["missing_expected_months"] = sorted(set(cfg["expected_months"]) - set(months))
    if cfg["require_all_months"] and log.data["missing_expected_months"]:
        raise ValueError(f"Missing required months: {log.data['missing_expected_months']}")
    return current


def engineer_features(df):
    """Add pickup-time features and direct distance. No fitted transformations."""
    hour = F.hour("pickup_datetime")
    # Use Monday=1 through Sunday=7.
    dow = (F.pmod(F.dayofweek("pickup_datetime") + 5, F.lit(7)) + 1).cast("int")
    lat1, lat2 = F.radians("pickup_latitude"), F.radians("dropoff_latitude")
    dlat = lat2 - lat1
    dlon = F.radians(F.col("dropoff_longitude") - F.col("pickup_longitude"))
    a = F.pow(F.sin(dlat / 2), 2) + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
    a = F.greatest(F.lit(0.0), F.least(F.lit(1.0), a))
    return (df.withColumn("pickup_hour", hour).withColumn("pickup_day_of_week", dow)
            .withColumn("is_weekend", (dow >= 6).cast("int"))
            .withColumn("is_rush_hour", ((dow <= 5) & (hour.between(7, 9) | hour.between(16, 18))).cast("int"))
            .withColumn("hour_sin", F.sin(hour * (2 * 3.141592653589793 / 24)))
            .withColumn("hour_cos", F.cos(hour * (2 * 3.141592653589793 / 24)))
            .withColumn("haversine_km", 2 * 6371.0088 * F.asin(F.sqrt(a)))
            .drop("dropoff_datetime"))


def save_cleaned(clean, cfg, log):
    with log.timed("feature_validation_and_write_parquet"):
        features = engineer_features(clean)
        assert "dropoff_datetime" not in features.columns
        log.data["cleaned_schema"] = features.schema.jsonValue()
        log.data["cleaned_month_counts"] = small_rows(features.groupBy("pickup_month").count().orderBy("pickup_month"))
        # Write each month across several files.
        features.repartition(cfg["output_partitions"]).write.mode(cfg["write_mode"]).partitionBy("pickup_month").parquet(
            cfg["output_dir"] + "/cleaned")
    clean.unpersist()
    log.save()
