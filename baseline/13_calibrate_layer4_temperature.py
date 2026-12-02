"""Fit each temperature on source validation, then evaluate it at hospital 1."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
results = root / "results"
assets = root / "assets"
assets.mkdir(exist_ok=True)

stage11 = "11_compare_linear_probe_vs_layer4"
stage12 = results / "12_check_layer4_reproducibility" / "ddca683511606d13"
files = {
    42: results / stage11 / "20261130_092356_669873" / "paired_predictions.csv",
    11: stage12 / "seed_11" / "results" / stage11 / "20261130_095052_479854" / "paired_predictions.csv",
    23: stage12 / "seed_23" / "results" / stage11 / "20261130_095714_519435" / "paired_predictions.csv",
}
edges = np.array([0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 1.00])
metrics, bins = [], []
reference = None


def nll(logits, labels):
    return np.logaddexp(0, (1 - 2 * labels) * logits).mean()


for seed, path in files.items():
    print(f"Seed {seed}: fitting on id_val and evaluating on val...", flush=True)
    data = pd.read_csv(path, usecols=["dataset_index", "split", "y_true", "layer4_fc_p1", "layer4_fc"])
    data = data.set_index("dataset_index", verify_integrity=True).sort_index()
    if reference is None:
        reference = data[["split", "y_true"]]
    if not reference.equals(data[["split", "y_true"]]) or set(data.split) != {"id_val", "val"}:
        raise ValueError("Validation IDs, labels or splits disagree across runs.")
    p = data.layer4_fc_p1.to_numpy()
    y = data.y_true.to_numpy(dtype=int)
    pred = data.layer4_fc.to_numpy()
    if not data.layer4_fc_p1.between(0, 1).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid probability or label.")
    # CSV probabilities may have rounded to 0 or 1. Clip only for finite log-odds.
    p_safe = np.clip(p, 1e-12, 1 - 1e-12)
    logits = np.log(p_safe) - np.log1p(-p_safe)
    source = data.split.eq("id_val").to_numpy()
    fit = minimize_scalar(lambda log_t: nll(logits[source] / np.exp(log_t), y[source]),
                          bounds=(-5, 5), method="bounded")
    if not fit.success:
        raise RuntimeError(f"Temperature fit failed for seed {seed}.")
    temperature = np.exp(fit.x)
    for split in ("id_val", "val"):
        mask = data.split.eq(split).to_numpy()
        labels, original = y[mask], pred[mask]
        for mode, t in [("before", 1.0), ("after", temperature)]:
            z = logits[mask] / t
            probs = expit(z)
            # Preserve the exported tie decision for exactly equal probabilities.
            predicted = np.where(z == 0, original, (z > 0).astype(int))
            changed = int(np.count_nonzero(predicted != original))
            if changed:
                raise ValueError(f"{changed} predictions disagree with exported classes.")
            correct = predicted == labels
            confidence = np.maximum(probs, 1 - probs)
            index = np.searchsorted(edges[1:-1], confidence, side="right")
            ece = 0.0
            for j, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
                selected = index == j
                count = selected.sum()
                acc = correct[selected].mean() if count else np.nan
                conf = confidence[selected].mean() if count else np.nan
                if count:
                    ece += count * abs(acc - conf) / len(labels)
                bins.append(dict(seed=seed, split=split, mode=mode, low=low, high=high,
                                 patches=count, confidence=conf, accuracy=acc))
            high_conf = confidence >= 0.99
            metrics.append(dict(seed=seed, split=split, mode=mode, temperature=t,
                                patches=len(labels), nll=nll(z, labels),
                                brier=np.mean((probs - labels)**2), ece=ece,
                                mean_confidence=confidence.mean(), accuracy=correct.mean(),
                                high99_patches=high_conf.sum(), high99_errors=(high_conf & ~correct).sum(),
                                changed_labels=changed))

scores = pd.DataFrame(metrics)
curves = pd.DataFrame(bins)
scores.to_csv(results / "13_temperature_metrics.csv", index=False)
curves.to_csv(results / "13_reliability_bins.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
for row, split in enumerate(("id_val", "val")):
    for col, seed in enumerate(files):
        ax = axes[row, col]
        ax.plot([50, 100], [50, 100], "--", color="#93999b", linewidth=1)
        for mode, color, marker in [("before", "#445a79", "o"), ("after", "#b34f31", "s")]:
            part = curves.query("seed == @seed and split == @split and mode == @mode and patches > 0")
            ax.plot(100 * part.confidence, 100 * part.accuracy, marker=marker,
                    markersize=4, color=color, label=mode.capitalize())
        ax.set_title(f"{split}  |  Seed {seed}")
        ax.grid(alpha=0.18)
        if row == 1:
            ax.set_xlabel("Mean confidence (%)")
        if col == 0:
            ax.set_ylabel("Observed accuracy (%)")
axes[0, 0].legend()
fig.suptitle("Layer4 reliability before and after source-fitted temperature scaling", fontsize=15)
fig.savefig(assets / "13_temperature_reliability.png", dpi=180)
plt.close(fig)
print(scores.query("split == 'val'").round(5).to_string(index=False))
