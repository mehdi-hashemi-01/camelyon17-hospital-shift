from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
results = root / "results"
print("[1/3] Reading stage 05 predictions...", flush=True)
data = pd.read_csv(results / "validation_predictions.csv")
high = data.loc[data["confidence"] >= 0.95].copy()
high["confidence_bin"] = "95-99"
high.loc[high["confidence"] >= 0.99, "confidence_bin"] = "99-100"

print("[2/3] Counting errors by split and confidence...", flush=True)
rows = []
for split in ("id_val", "val"):
    for interval in ("95-99", "99-100"):
        group = high[(high["split"] == split) & (high["confidence_bin"] == interval)]
        positives = group["y_true"] == 1
        negatives = group["y_true"] == 0
        fn = (positives & (group["y_pred"] == 0)).sum()
        fp = (negatives & (group["y_pred"] == 1)).sum()
        rows.append({
            "split": split, "confidence_bin": interval, "patches": len(group),
            "actual_positives": positives.sum(),
            "actual_negatives": negatives.sum(), "false_negatives": fn, "false_positives": fp,
            "errors": fn + fp,
            "error_pct": 100 * (fn + fp) / len(group) if len(group) else None,
            "fn_pct_of_actual_positives": 100 * fn / positives.sum() if positives.any() else None,
            "fp_pct_of_actual_negatives": 100 * fp / negatives.sum() if negatives.any() else None,
        })

summary = pd.DataFrame(rows)
summary.to_csv(results / "high_confidence_error_summary.csv", index=False)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

print("[3/3] Saving individual errors for image review...", flush=True)
errors = high.loc[high["y_true"] != high["y_pred"]].copy()
errors["error_type"] = errors["y_true"].map({1: "FN", 0: "FP"})
errors = errors.sort_values(["split", "error_type", "confidence", "dataset_index"],
                            ascending=[True, True, False, True])
errors.to_csv(results / "high_confidence_errors.csv", index=False)
print(f"Saved {len(errors):,} misclassified patches and the summary in {results}")
