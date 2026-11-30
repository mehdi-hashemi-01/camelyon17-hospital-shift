"""One paired continuation epoch from the stage 03 checkpoint. Run in PyCharm."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18

import settings
from settings import BATCH_SIZE, DATA, MODEL, ROOT, SEED, image_transform

HEAD_LR = 0.001
LAYER4_LR = 0.00001
NAMES = ["baseline", "fc_only", "layer4_fc"]
SPLITS = ["id_val", "val"]
EDGES = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def fixed_groups(data):
    folder = DATA / "camelyon17_v1.0"
    meta = pd.read_csv(folder / "metadata.csv", dtype={"patient": str})
    ids = data.get_subset("val").indices
    val = meta.iloc[np.asarray(ids)]
    positive = val[(val.center == 1) & (val.tumor == 1)]
    groups = pd.Series("", index=val.index, dtype=str, name="group")
    groups.loc[positive[positive.slide == 11].index] = "slide11_positive"
    for row in positive[positive.slide.isin([16, 17])].itertuples():
        stem = f"patient_{row.patient}_node_{row.node}"
        image_path = folder / "patches" / stem / f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if (rgb.min(axis=2) >= 220).mean() >= 0.30:
            groups.loc[row.Index] = f"slide{row.slide}_bright_positive"
    groups = groups[groups != ""]
    if groups.nunique() != 3:
        raise ValueError("Expected three nonempty subgroups in validation metadata.")
    return groups


def metrics(y, pred, prob, conf):
    correct = y == pred
    bins = np.searchsorted(EDGES, conf, side="right")
    # Summing the absolute bin totals and dividing by N weights each bin by size.
    ece = np.abs(np.bincount(bins, weights=conf - correct)).sum() / len(y)
    return dict(patches=len(y), accuracy=correct.mean(), sensitivity=pred[y == 1].mean(),
                false_positive_rate=pred[y == 0].mean(), binary_brier=((prob - y)**2).mean(),
                mean_confidence=conf.mean(), ece=ece)


def progress(label, batch, total, start):
    elapsed = perf_counter() - start
    print(f"{label} | {batch:,}/{total:,} batches | {batch / total:.1%} | "
          f"elapsed {elapsed:.0f}s | ETA {elapsed * (total - batch) / batch:.0f}s", flush=True)


def main():
    started = perf_counter()
    print("[1/4] Reading checkpoint and preparing fixed validation groups...", flush=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", flush=True)
    base = resnet18(weights=None, num_classes=2)
    base.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    base.requires_grad_(False).eval().to(device)
    if hasattr(settings, "load_camelyon17"):
        data = settings.load_camelyon17()
    else:
        from wilds import get_dataset
        data = get_dataset(dataset="camelyon17", root_dir=str(DATA), download=False)
    groups = fixed_groups(data)
    print(groups.value_counts().to_string(), flush=True)

    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results" / Path(__file__).stem / run
    out.mkdir(parents=True)
    print("Run folder:", out, flush=True)
    head, tuned = deepcopy(base), deepcopy(base)
    head.fc.requires_grad_(True)
    tuned.fc.requires_grad_(True)
    tuned.layer4.requires_grad_(True)
    # Keep all BN running statistics fixed in both arms while allowing gradients.
    optimizers = [torch.optim.Adam(head.fc.parameters(), lr=HEAD_LR),
                  torch.optim.Adam([dict(params=tuned.fc.parameters(), lr=HEAD_LR),
                                    dict(params=tuned.layer4.parameters(), lr=LAYER4_LR)])]
    subset = data.get_subset("train", transform=image_transform())
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    print("[2/4] One shared training epoch: fc_only and layer4_fc...", flush=True)
    start = last = perf_counter()
    for batch, (images, labels, _) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        for model, optimizer in zip((head, tuned), optimizers):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
        if batch == 1 or batch == len(loader) or perf_counter() - last >= 15:
            progress("train", batch, len(loader), start)
            last = perf_counter()
    # Only save parameters updated in this experiment. Load over the original
    # checkpoint with load_state_dict(update, strict=False) to restore each arm.
    for name, model in zip(NAMES[1:], (head, tuned)):
        update = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
        torch.save(update, out / f"{name}_update.pt")

    print("[3/4] Evaluating three models on identical validation patches...", flush=True)
    frames = []
    for split in SPLITS:
        subset = data.get_subset(split, transform=image_transform())
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)
        offset = 0
        start = last = perf_counter()
        with torch.inference_mode():
            for batch, (images, labels, _) in enumerate(loader, 1):
                size = len(labels)
                row = dict(dataset_index=np.asarray(subset.indices[offset:offset + size]),
                           split=split, y_true=labels.numpy())
                images = images.to(device)
                for name, model in zip(NAMES, (base, head, tuned)):
                    probs = model(images).softmax(dim=1).cpu()
                    conf, pred = probs.max(dim=1)
                    row[name] = pred.numpy()
                    row[name + "_p1"] = probs[:, 1].numpy()
                    row[name + "_confidence"] = conf.numpy()
                frames.append(pd.DataFrame(row))
                offset += size
                if batch == 1 or batch == len(loader) or perf_counter() - last >= 15:
                    progress(split, batch, len(loader), start)
                    last = perf_counter()

    print("[4/4] Writing paired metrics, transitions and figure...", flush=True)
    predictions = pd.concat(frames, ignore_index=True).set_index("dataset_index", verify_integrity=True)
    predictions = predictions.join(groups)
    selected = predictions.dropna(subset=["group"])
    if len(selected) != len(groups) or not (selected.y_true.eq(1) & selected.split.eq("val")).all():
        raise ValueError("Fixed group IDs disagree with validation predictions.")
    predictions.to_csv(out / "paired_predictions.csv")
    rows = []
    for split, group in predictions.groupby("split"):
        for name in NAMES:
            scores = metrics(group.y_true.to_numpy(), group[name].to_numpy(),
                             group[name + "_p1"].to_numpy(), group[name + "_confidence"].to_numpy())
            rows.append(dict(split=split, model=name, **scores))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "validation_metrics.csv", index=False)
    print(summary.round(4).to_string(index=False))

    changes = []
    for group_name, group in selected.groupby("group"):
        for before, after in [("baseline", "fc_only"), ("baseline", "layer4_fc"),
                              ("fc_only", "layer4_fc")]:
            old = group[before] == group.y_true
            new = group[after] == group.y_true
            changes.append(dict(group=group_name, patches=len(group), before=before, after=after,
                                missed_before=(~old).sum(), missed_after=(~new).sum(),
                                corrected=(~old & new).sum(), regressed=(old & ~new).sum()))
    changes = pd.DataFrame(changes)
    changes.to_csv(out / "subgroup_transitions.csv", index=False)
    print(changes.to_string(index=False))

    assets = ROOT / "assets" / Path(__file__).stem / run
    assets.mkdir(parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, split in zip(axes, SPLITS):
        values = summary[summary.split == split].set_index("model")
        values = values.loc[NAMES, ["accuracy", "sensitivity", "false_positive_rate"]]
        (100 * values.T).plot.bar(ax=ax, color=["#657487", "#19847c", "#b54f32"], rot=0)
        ax.set(title=split, ylabel="Percent", ylim=(0, 102))
        ax.set_xticklabels(["Accuracy", "Sensitivity", "False-positive rate"])
        ax.legend(title=None, fontsize=8)
    fig.suptitle("Paired comparison after one continuation epoch")
    fig.savefig(assets / "validation_comparison.png", dpi=170)
    plt.close(fig)
    print(f"Saved {out} and {assets} | total {perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
