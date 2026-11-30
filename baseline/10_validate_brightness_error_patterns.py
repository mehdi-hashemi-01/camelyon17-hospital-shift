"""Compare false-negative rates across bright-area bins on hospital 1 slides."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from settings import DATA, ROOT

RGB_MIN = 220
REFERENCE = [13, 16]
BINS = ["0–<10", "10–<30", "30–<50", "50–100"]
dataset = DATA / "camelyon17_v1.0"
results = ROOT / "results"
assets = ROOT / "assets" / Path(__file__).stem


def bright_percent(row):
    stem = f"patient_{row.patient}_node_{row.node}"
    path = dataset / "patches" / stem / f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return 100 * (rgb.min(axis=2) >= RGB_MIN).mean()


def save_heatmap(table, slides, subtitle, filename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.4 + 0.70 * len(slides)),
                             constrained_layout=True)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#e7ebed")
    for ax, scope in zip(axes, ["All predictions", "Confidence >=99%"]):
        cells = table[table.scope == scope].set_index(["slide", "bright_bin"])
        rates = cells.fn_rate_pct.unstack().reindex(index=slides, columns=BINS)
        image = ax.imshow(rates.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for y, slide in enumerate(slides):
            for x, label in enumerate(BINS):
                cell = cells.loc[(slide, label)]
                n = int(cell.positives)
                text = "No patches"
                if n:
                    text = f"{cell.fn_rate_pct:.1f}%\n{int(cell.false_negatives):,} / {n:,}"
                color = "white" if cell.fn_rate_pct >= 65 else "#232322"
                ax.text(x, y, text, ha="center", va="center", color=color, fontsize=9)
        ax.set(xticks=range(4), xticklabels=BINS, yticks=range(len(slides)),
               yticklabels=slides, xlabel="Bright area per patch (%)", ylabel="Slide", title=scope)
    fig.suptitle(f"{subtitle}  |  Hospital 1\nFalse negatives / actual positive patches", fontsize=14)
    fig.colorbar(image, ax=axes, label="False-negative rate (%)", shrink=0.8)
    fig.savefig(assets / filename, dpi=180)
    plt.close(fig)


print("[1/3] Matching validation patches to the original slides...", flush=True)
pred = pd.read_csv(results / "validation_predictions.csv")
meta = pd.read_csv(dataset / "metadata.csv", dtype={"patient": str})
cols = ["center", "tumor", "slide", "patient", "node", "x_coord", "y_coord"]
val = pred.query("split == 'val' and hospital == 1").join(
    meta[cols], on="dataset_index", validate="one_to_one")
if val.empty or not (val.center.eq(val.hospital) & val.tumor.eq(val.y_true)).all():
    raise ValueError("Check the dataset version and the stage 05 predictions.")
slides = sorted(val.slide.unique())
remaining = [slide for slide in slides if slide not in REFERENCE]
if not remaining or not set(REFERENCE).issubset(slides):
    raise ValueError("Expected slides 13 and 16 plus additional hospital 1 slides.")

positive = val[val.y_true == 1].copy()
print(f"[2/3] Measuring bright area in {len(positive):,} positive patches...", flush=True)
values = []
for i, row in enumerate(positive.itertuples(), 1):
    values.append(bright_percent(row))
    if i % 1000 == 0 or i == len(positive):
        print(f"  {i:,}/{len(positive):,} patches", flush=True)
positive["bright_bin"] = pd.cut(values, bins=[0, 10, 30, 50, np.inf], labels=BINS, right=False)
positive["missed"] = positive.y_pred == 0

print("[3/3] Exporting tables and heatmaps...", flush=True)
rows = []
for scope, group in [("All predictions", positive),
                     ("Confidence >=99%", positive[positive.confidence >= 0.99])]:
    for slide in slides:
        for label in BINS:
            cell = group[(group.slide == slide) & (group.bright_bin == label)]
            n = len(cell)
            fn = int(cell.missed.sum())
            rows.append(dict(cohort="reference" if slide in REFERENCE else "remaining",
                             slide=slide, scope=scope, bright_bin=label,
                             positives=n, false_negatives=fn,
                             fn_rate_pct=100 * fn / n if n else np.nan))
table = pd.DataFrame(rows)
table.to_csv(results / "brightness_error_by_slide.csv", index=False)
assets.mkdir(parents=True, exist_ok=True)
save_heatmap(table, remaining, "Remaining slides", "remaining_slides.png")
save_heatmap(table, REFERENCE, "Stage 09 reference slides", "reference_slides.png")
print(f"Saved brightness_error_by_slide.csv in {results}")
print(f"Saved both PNGs in {assets}")
