"""Review paired Camelyon17 validation patches. Run this file in PyCharm."""
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from settings import DATA, ROOT, SEED

PAIRS = 12
dataset = DATA / "camelyon17_v1.0"
results = ROOT / "results"
assets = ROOT / "assets" / Path(__file__).stem


def patch_path(row):
    stem = f"patient_{row.patient}_node_{row.node}"
    return Path("patches") / stem / f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"


def select_pairs(group, error_name, control_name):
    # Shuffle first, then cycle through slides before taking a second error per slide.
    pool = group.sample(frac=1, random_state=SEED)
    errors = pool[pool.y_true != pool.y_pred].copy()
    controls = pool[pool.y_true == pool.y_pred].copy()
    errors["round"] = errors.groupby("slide").cumcount()
    count = min(PAIRS, len(errors), len(controls))
    errors = errors.sort_values("round", kind="stable").head(count)
    matches = {}
    # Reserve same-slide controls before assigning any fallback controls.
    for index, error in errors.iterrows():
        same = controls[controls.slide == error.slide]
        if not same.empty:
            matches[index] = same.index[0]
            controls = controls.drop(same.index[0])

    rows = []
    for pair, (index, error) in enumerate(errors.iterrows(), 1):
        control_id = matches.get(index)
        if control_id is None:
            control_id = controls.index[0]
            controls = controls.drop(control_id)
        control = group.loc[control_id]
        for sample, role in [(error, error_name), (control, control_name)]:
            rows.append(dict(sample, panel=error_name, pair=pair, role=role,
                             same_slide=error.slide == control.slide,
                             image_path=patch_path(sample).as_posix()))
    return rows


def draw_panel(samples, title, filename):
    pairs = samples["pair"].nunique()
    fig, axes = plt.subplots(ceil(pairs / 2), 4, figsize=(10, 2.45 * ceil(pairs / 2) + 1),
                             squeeze=False)
    fig.patch.set_facecolor("#f5f5f0")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, samples.itertuples()):
        with Image.open(dataset / row.image_path) as image:
            ax.imshow(image.convert("RGB"), interpolation="nearest")
        color = "#993d29" if row.role in ("FN", "FP") else "#17675d"
        ax.set_title(f"{row.pair:02d}  {row.role}   |   {row.confidence:.2%}",
                     color=color, fontsize=10, fontweight="bold", pad=4)
        ax.text(0.5, -0.04, f"Patch {row.dataset_index}  /  Slide {row.slide}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8)
    fig.suptitle(title + "\nHospital 1  |  Validation  |  Confidence ≥99%",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.01, 1, 0.95), h_pad=1.8)
    fig.savefig(assets / filename, dpi=160)
    plt.close(fig)


print("[1/3] Reading predictions and matching metadata...", flush=True)
pred = pd.read_csv(results / "validation_predictions.csv")
pred = pred.query("split == 'val' and hospital == 1 and confidence >= 0.99").copy()
meta = pd.read_csv(dataset / "metadata.csv", dtype={"patient": str})
# Stage 05 exported the original WILDS row position, not the index within val.
review = pred.join(meta[["patient", "node", "slide", "center", "tumor", "x_coord", "y_coord"]],
                   on="dataset_index", validate="one_to_one")
if review.empty or not (review.center.eq(review.hospital) & review.tumor.eq(review.y_true)).all():
    raise ValueError("Check the dataset version: hospital or label differs at the exported index.")

print("[2/3] Computing per-slide counts and conditional error rates...", flush=True)
review["fn"] = (review.y_true == 1) & (review.y_pred == 0)
review["fp"] = (review.y_true == 0) & (review.y_pred == 1)
summary = review.groupby(["slide", "patient", "node"]).agg(
    patches=("dataset_index", "size"), positives=("y_true", "sum"),
    false_negatives=("fn", "sum"), false_positives=("fp", "sum")).reset_index()
summary["negatives"] = summary.patches - summary.positives
for errors, total, rate in [("false_negatives", "positives", "fn_rate_pct"),
                           ("false_positives", "negatives", "fp_rate_pct")]:
    summary[rate] = 100 * summary[errors] / summary[total].where(summary[total] > 0)
summary = summary.sort_values("false_negatives", ascending=False)
summary.to_csv(results / "visual_review_slide_summary.csv", index=False)
print(summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))

print("[3/3] Selecting controls and rendering paired images...", flush=True)
assets.mkdir(parents=True, exist_ok=True)
rows = []
for label, error, control, title in [(1, "FN", "TP", "Missed positives and correct positives"),
                                     (0, "FP", "TN", "False alarms and correct negatives")]:
    selected = select_pairs(review[review.y_true == label], error, control)
    if not selected:
        raise ValueError(f"No eligible {error}/{control} pairs in this validation set.")
    draw_panel(pd.DataFrame(selected), title, f"{error.lower()}_vs_{control.lower()}.png")
    rows.extend(selected)
    print(f"{error}/{control}: {len(selected) // 2} pairs", flush=True)

pd.DataFrame(rows).drop(columns=["fn", "fp"]).to_csv(results / "visual_review_samples.csv", index=False)
print(f"Saved panels in {assets} and both visual_review CSV files in {results}.")
