from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
results = root / "results"
assets = root / "assets" / "06_analyze_calibration"
assets.mkdir(parents=True, exist_ok=True)

print("[1/3] Reading stage 05 predictions...", flush=True)
data = pd.read_csv(results / "validation_predictions.csv",
                   usecols=["split", "confidence", "is_correct"])
if set(data["split"]) != {"id_val", "val"}:
    raise ValueError("Expected both id_val and val.")
if not data["confidence"].between(0.5, 1).all() or not data["is_correct"].isin([0, 1]).all():
    raise ValueError("Invalid confidence or correctness value.")

print("[2/3] Computing calibration by confidence interval...", flush=True)
edges = [50, 60, 70, 80, 90, 95, 99, 100]
labels = [f"{low}-{high}" for low, high in zip(edges, edges[1:])]
rows = []
for split, group in data.groupby("split"):
    for low, high, label in zip(edges, edges[1:], labels):
        # Left-inclusive bins. The final bin includes confidence exactly 1.
        selected = group[group["confidence"] >= low / 100]
        if high < 100:
            selected = selected[selected["confidence"] < high / 100]
        count = len(selected)
        confidence = selected["confidence"].mean()
        accuracy = selected["is_correct"].mean()
        rows.append([split, label, count, confidence, accuracy, 100 * (confidence - accuracy)])

table = pd.DataFrame(rows, columns=["split", "confidence_bin_pct", "patches",
                                    "mean_confidence", "accuracy", "gap_pp"])
table.to_csv(results / "calibration_bins.csv", index=False)
print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

print("[3/3] Drawing calibration and patch counts...", flush=True)
fig, (curve, counts) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
curve.plot([50, 100], [50, 100], "--", color="gray", label="Perfect calibration")
for split, color, marker, offset in [("id_val", "#126B74", "o", -0.19),
                                    ("val", "#B34726", "s", 0.19)]:
    bins = table[table["split"] == split]
    curve.plot(100 * bins["mean_confidence"], 100 * bins["accuracy"],
               marker=marker, color=color, label=split)
    counts.bar([i + offset for i in range(len(bins))], bins["patches"],
               width=0.37, color=color, label=split)
    ece = (bins["patches"] * bins["gap_pp"].abs()).sum() / bins["patches"].sum()
    print(f"[{split}] Weighted absolute calibration gap (ECE): {ece:.2f} pp")

curve.set(title="Reliability by confidence bin", xlabel="Mean confidence (%)",
          ylabel="Observed accuracy (%)", xlim=(49, 101))
curve.legend()
counts.set(title="Patches per confidence bin", xlabel="Confidence interval (%)",
           ylabel="Number of patches", xticks=range(len(labels)))
counts.set_xticklabels(labels, rotation=30, ha="right")
counts.legend()
for axis in (curve, counts):
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
fig.suptitle("Camelyon17 validation calibration", fontsize=16)
image = assets / "validation_calibration.png"
fig.savefig(image, dpi=180)
plt.close(fig)
print(f"Saved {results / 'calibration_bins.csv'} and {image}")
