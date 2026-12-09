"""Load configuration, start Spark, and record execution times."""
import glob
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.preprocessing.json"


def load_config(path=None):
    path = Path(path or os.environ.get("TAXI_CONFIG", DEFAULT_CONFIG)).expanduser().resolve()
    cfg = json.loads(path.read_text())
    for key in ("sample_fraction", "plot_sample_fraction"):
        if not 0 < cfg[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    for key in ("cpus", "shuffle_partitions", "output_partitions", "plot_max_rows"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["write_mode"] not in ("errorifexists", "overwrite"):
        raise ValueError("write_mode must be errorifexists or overwrite")
    if not 0 < cfg["min_duration_min"] < cfg["max_duration_min"]:
        raise ValueError("Duration bounds must satisfy 0 < min < max")
    for key in ("longitude_bounds", "latitude_bounds", "passenger_bounds"):
        if len(cfg[key]) != 2 or cfg[key][0] >= cfg[key][1]:
            raise ValueError(f"Invalid {key}")
    root = path.parent
    cfg["input_paths"] = [str((root / Path(p).expanduser()).resolve()) for p in cfg["input_paths"]]
    cfg["output_dir"] = str((root / Path(cfg["output_dir"]).expanduser()).resolve())
    cfg["config_path"] = str(path)
    return cfg


def input_files(cfg):
    files = sorted({p for pattern in cfg["input_paths"] for p in glob.glob(pattern) if Path(p).is_file()})
    if not files:
        raise FileNotFoundError(f"No CSV files matched {cfg['input_paths']}")
    return files


def make_spark(cfg, name):
    os.environ.setdefault("PYSPARK_PYTHON", os.sys.executable)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName(name).master(f"local[{cfg['cpus']}]")
             .config("spark.driver.memory", cfg["driver_memory"])
             .config("spark.sql.shuffle.partitions", str(cfg["shuffle_partitions"]))
             .config("spark.default.parallelism", str(cfg["cpus"]))
             .config("spark.sql.session.timeZone", "America/New_York")
             .config("spark.sql.ansi.enabled", "false")
             .config("spark.sql.csv.parser.columnPruning.enabled", "false")
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.sql.execution.arrow.pyspark.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


class RunLog:
    def __init__(self, cfg, name):
        self.directory = Path(cfg["output_dir"]) / "reports"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.data = {"config": cfg, "timings_seconds": {}}

    @contextmanager
    def timed(self, operation):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.data["timings_seconds"][operation] = round(elapsed, 3)
            print(f"{operation}: {elapsed:.2f} s")

    def save(self):
        (self.directory / f"{self.name}.json").write_text(json.dumps(self.data, indent=2, default=str))


def small_rows(df, max_rows=1000):
    """Collect a small report, with a row limit."""
    rows = df.limit(max_rows + 1).collect()
    if len(rows) > max_rows:
        raise ValueError(f"Report exceeded {max_rows} rows; aggregate more before collecting")
    return [r.asDict(recursive=True) for r in rows]
