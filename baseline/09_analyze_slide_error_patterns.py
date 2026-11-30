"""Compare missed and correctly classified positive patches on slides 16 and 13."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from settings import DATA, ROOT

SLIDES = (16, 13)
BRIGHT_MIN = 220  # A bright pixel must reach this value in all three RGB channels.
CONFIDENCE_MIN = 0.99
dataset = DATA / "camelyon17_v1.0"
results = ROOT / "results"
assets = ROOT / "assets" / "09_analyze_slide_error_patterns"
assets.mkdir(parents=True, exist_ok=True)


def bright_percent(row):
    stem = f"patient_{row.patient}_node_{row.node}"
    path = dataset / "patches" / stem / f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return 100 * (rgb.min(axis=2) >= BRIGHT_MIN).mean()


print("[1/3] Matching validation predictions to slide coordinates...", flush=True)
pred = pd.read_csv(results / "validation_predictions.csv")
meta = pd.read_csv(dataset / "metadata.csv", dtype={"patient": str})
positive = pred.query("split == 'val' and hospital == 1 and y_true == 1")
columns = ["patient", "node", "slide", "center", "tumor", "x_coord", "y_coord"]
patches = positive.join(meta[columns], on="dataset_index", validate="one_to_one")
if not (patches.center.eq(patches.hospital) & patches.tumor.eq(patches.y_true)).all():
    raise ValueError("Metadata and stage 05 predictions disagree on hospital or label.")
patches = patches[patches.slide.isin(SLIDES)].copy()
if set(patches.slide) != set(SLIDES):
    raise ValueError("Expected positive validation patches from both slides 16 and 13.")

print(f"[2/3] Measuring bright area in {len(patches):,} original patches...", flush=True)
values = []
for i, row in enumerate(patches.itertuples(), 1):
    values.append(bright_percent(row))
    if i % 1000 == 0 or i == len(patches):
        print(f"  Read {i:,}/{len(patches):,} images", flush=True)
patches["bright_pct"] = values
patches["outcome"] = np.where(patches.y_pred == 0, "FN", "TP")
patches["high_confidence"] = patches.confidence >= CONFIDENCE_MIN

print("[3/3] Saving maps, distributions and tables...", flush=True)
colors = {"TP": "#13716c", "FN": "#bc4931"}
maps, map_axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
curves, curve_axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True,
                                     sharex=True, sharey=True)
summary = []
for r, slide in enumerate(SLIDES):
    slide_data = patches[patches.slide == slide]
    for c, scope in enumerate(["All confidence levels", "Confidence >=99%"]):
        group = slide_data if c == 0 else slide_data[slide_data.high_confidence]
        ax = map_axes[r, c]
        curve = curve_axes[r, c]
        fn = (group.outcome == "FN").sum()
        rate = 100 * fn / len(group) if len(group) else np.nan
        record = dict(slide=slide, scope=scope, positive_patches=len(group),
                      false_negatives=fn, fn_rate_pct=rate, bright_rgb_min=BRIGHT_MIN)
        for role in ("TP", "FN"):
            subset = group[group.outcome == role]
            label = f"{role}  (n={len(subset):,})"
            ax.scatter(subset.x_coord, subset.y_coord, s=5 if role == "TP" else 14,
                       alpha=0.55 if role == "TP" else 0.9, color=colors[role],
                       marker="o" if role == "TP" else "x", label=label)
            bright = subset.bright_pct.sort_values().to_numpy()
            record[f"{role.lower()}_median_bright_pct"] = subset.bright_pct.median()
            if len(bright):
                fraction = 100 * np.arange(1, len(bright) + 1) / len(bright)
                curve.step(np.r_[0, bright, 100], np.r_[0, fraction, 100],
                           where="post", color=colors[role], linewidth=2, label=label)
        summary.append(record)
        # Reuse both coordinate limits across the two maps of the same slide.
        ax.set_xlim(slide_data.x_coord.min() - 100, slide_data.x_coord.max() + 100)
        ax.set_ylim(slide_data.y_coord.max() + 100, slide_data.y_coord.min() - 100)
        ax.set_aspect("equal", adjustable="box")
        ax.set(title=f"Slide {slide} | {scope}", xlabel="Patch x", ylabel="Patch y")
        curve.set(title=f"Slide {slide} | {scope}", xlabel="Bright area per patch (%)",
                  ylabel="Cumulative patches (%)", xlim=(0, 100), ylim=(0, 102))
        for panel in (ax, curve):
            panel.set_axisbelow(True)
            panel.grid(alpha=0.15)
            panel.legend(fontsize=8, loc="best")
        print(f"Slide {slide} | {scope}: {fn:,} missed / {len(group):,} positives")

maps.suptitle("Hospital 1  |  Where positive patches were missed", fontsize=16)
curves.suptitle(f"Bright area in positive patches  |  R, G and B each ≥ {BRIGHT_MIN}", fontsize=16)
maps.savefig(assets / "positive_patch_maps.png", dpi=170)
curves.savefig(assets / "bright_area_distributions.png", dpi=170)
plt.close(maps)
plt.close(curves)
pd.DataFrame(summary).to_csv(results / "slide_error_pattern_summary.csv", index=False)
patches.to_csv(results / "slide_positive_patch_details.csv", index=False)
print(f"Saved PNGs in {assets} and CSVs in {results}.")
