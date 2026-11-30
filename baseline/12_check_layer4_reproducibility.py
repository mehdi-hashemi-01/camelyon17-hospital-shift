"""Run in PyCharm beside stage 11. Compare continuation seeds 42, 11 and 23."""
import hashlib
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import MODEL, ROOT

STAGE11 = "11_compare_linear_probe_vs_layer4"
REFERENCE_RUN = "20261130_092356_669873"
REFERENCE = ROOT / "results" / STAGE11 / REFERENCE_RUN
STAGE12 = Path(__file__).stem
METRICS = ["accuracy", "sensitivity", "false_positive_rate", "binary_brier", "ece"]


def read_predictions(folder):
    table = pd.read_csv(folder / "paired_predictions.csv", dtype={"group": "string"})
    return table.set_index("dataset_index", verify_integrity=True).sort_index()


def summarize(runs, out):
    metrics, changes = [], []
    reference = read_predictions(runs[42])
    for seed, folder in runs.items():
        predictions = read_predictions(folder)
        fixed = ["split", "y_true", "group", "baseline"]
        if not predictions[fixed].equals(reference[fixed]) or not np.allclose(
                predictions.baseline_p1, reference.baseline_p1, atol=1e-5, rtol=1e-5):
            raise ValueError(f"Seed {seed}: baseline predictions, patch IDs or groups differ.")
        scores = pd.read_csv(folder / "validation_metrics.csv").set_index(["split", "model"])
        for split in ["val", "id_val"]:
            for metric in METRICS:
                a = scores.loc[(split, "fc_only"), metric]
                b = scores.loc[(split, "layer4_fc"), metric]
                scale = 1 if metric == "binary_brier" else 100
                metrics.append(dict(seed=seed, split=split, metric=metric,
                                    unit="score" if scale == 1 else "percentage points",
                                    fc_only=a * scale, layer4_fc=b * scale, delta=(b - a) * scale))
        for group, rows in predictions.dropna(subset=["group"]).groupby("group"):
            old = rows.fc_only.eq(rows.y_true)
            new = rows.layer4_fc.eq(rows.y_true)
            fixed_count = int((~old & new).sum())
            lost_count = int((old & ~new).sum())
            changes.append(dict(seed=seed, group=group, patches=len(rows), corrected=fixed_count,
                                regressed=lost_count, net_corrected=fixed_count - lost_count))

    metrics = pd.DataFrame(metrics)
    changes = pd.DataFrame(changes)
    metrics.to_csv(out / "paired_deltas_by_seed.csv", index=False)
    changes.to_csv(out / "subgroup_changes_by_seed.csv", index=False)
    stats = metrics.groupby(["split", "metric", "unit"]).delta.agg(["count", "mean", "std", "min", "max"])
    stats.to_csv(out / "paired_delta_summary.csv")
    print(stats.round(4).to_string())
    print(changes.to_string(index=False))

    val = metrics.query("split == 'val'").pivot(index="seed", columns="metric", values="delta")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    val[["sensitivity", "false_positive_rate"]].plot.bar(
        ax=axes[0], color=["#19786f", "#d18336"], rot=0)
    axes[0].set(title="Hospital 1 | Layer4 + head minus head only", ylabel="Percentage points")
    axes[0].legend(["Sensitivity", "False-positive rate"], fontsize=8)
    changes.pivot(index="seed", columns="group", values="net_corrected").plot.bar(
        ax=axes[1], rot=0, color=["#19786f", "#526d94", "#d18336"])
    axes[1].set(title="Fixed positive subgroups", ylabel="Corrected minus regressed (patches)")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_xlabel("Continuation seed")
    assets = ROOT / "assets" / STAGE12 / out.name
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / "paired_seed_comparison.png", dpi=170)
    plt.close(fig)
    print(f"Saved tables in {out} and PNG in {assets}", flush=True)


def main():
    stage = import_module(STAGE11)
    runs = {42: REFERENCE}
    read_predictions(REFERENCE)  # Check the historical run before starting training.
    digest = hashlib.sha256()
    for path in [MODEL, Path(stage.__file__), REFERENCE / "paired_predictions.csv",
                 Path(__file__).with_name("settings.py")]:
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    out = ROOT / "results" / STAGE12 / digest.hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    for seed in (11, 23):
        # Each seed gets its own output root. Stage 11 still reads DATA and MODEL
        # from the original settings and starts each arm from the same checkpoint.
        seed_root = out / f"seed_{seed}"
        marker = seed_root / "completed_run.txt"
        if marker.is_file():
            runs[seed] = seed_root / marker.read_text(encoding="utf-8").strip()
            print(f"Reusing completed seed {seed}: {runs[seed]}", flush=True)
            continue
        print(f"Starting paired continuation seed {seed}...", flush=True)
        stage.ROOT = seed_root
        stage.SEED = seed
        parent = seed_root / "results" / STAGE11
        previous = set(parent.glob("*"))
        stage.main()
        created, = set(parent.glob("*")) - previous
        runs[seed] = created
        marker.write_text(str(created.relative_to(seed_root)), encoding="utf-8")
    summarize(runs, out)


if __name__ == "__main__":
    main()
