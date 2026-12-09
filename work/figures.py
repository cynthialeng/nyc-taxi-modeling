"""Plot aggregate results computed by Spark and write the validation comparison."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_results(results, output=None):
    results = Path(results)
    output = Path(output) if output is not None else results.parent
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results / "test.json").read_text())
    name = summary["champion"]
    rows = []
    for model in ["LR", "RF", "GBT"]:
        item = json.loads((results / (model + "_validation.json")).read_text())
        rows.append({"model": model, **{k: item["validation"][k] for k in ["n", "MAE", "RMSE", "R2"]},
                     **{k: item[k] for k in ["pilot_seconds", "cv_seconds", "full_fit_seconds"]},
                     "parameters": json.dumps(item["params"])})
    with (output / "validation_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = ["Linear regression", "Random forest", "Gradient-boosted trees"]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    bars = ax.bar(labels, [row["MAE"] for row in rows], width=0.57,
                  color=["#087c8b" if row["model"] == name else "#7992a6" for row in rows])
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.set_ylim(0, max(row["MAE"] for row in rows) * 1.17)
    ax.set_ylabel("MAE (minutes)")
    ax.set_title(f"Validation MAE by model\n{rows[0]['n']:,} validation trips · Lower is better", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "validation_mae_by_model.png", dpi=180)
    plt.show()
    plt.close(fig)

    grid = json.loads((results / (name + "_cv.json")).read_text())["grid"]
    xkey = {"RF": "maxDepth", "GBT": "maxDepth", "LR": "regParam"}[name]
    other = next((k for k in grid[0]["params"] if k != xkey), None)
    values = sorted({r["params"][other] for r in grid}) if other else [None]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for value in values:
        pts = sorted((r for r in grid if not other or r["params"][other] == value),
                     key=lambda r: r["params"][xkey])
        ax.plot([r["params"][xkey] for r in pts], [r["cv_mae"] for r in pts],
                marker="o", label=f"{other} = {value}" if other else None)
    if other:
        ax.legend()
    ax.set(xticks=sorted({r["params"][xkey] for r in grid}),
           xlabel=xkey, ylabel="Mean 3-fold MAE (minutes)", title=f"{name} sensitivity on training folds")
    fig.savefig(output / "champion_sensitivity.png", dpi=160)
    plt.show()
    plt.close(fig)

    groups = summary["groups"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, (key, title) in zip(axes, [("pickup_hour", "Pickup hour"),
                                       ("pickup_day_of_week", "Pickup weekday"),
                                       ("distance_km", "Direct distance (km)")]):
        data = groups[key]
        if key == "distance_km":
            order = ["0-2", "2-5", "5-10", "10-20", "20+"]
            data = sorted(data, key=lambda row: order.index(row[key]))
        x = [r[key] for r in data]
        ax.plot(x, [r["MAE"] for r in data], marker=".", color="#006d77", label="Mean absolute error")
        ax.plot(x, [r["bias"] for r in data], marker=".", color="#ae431e", label="Mean signed error")
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set_xlabel(title)
        if key == "pickup_day_of_week":
            ax.set_xticks(range(1, 8), ["M", "Tu", "W", "Th", "F", "Sa", "Su"])
    axes[0].set_ylabel("Minutes")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{name} test errors  |  positive signed error = overprediction")
    fig.savefig(output / "test_error_by_group.png", dpi=160)
    plt.show()
    plt.close(fig)
