"""Final hospital 2 evaluation with a protocol selected on hospital 1."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibration_study import ASSETS, RESULTS, balanced_draw, read_hospital, source_temperatures, stage14


def matches_validation(model, reference, dataset, device, settings):
    import torch
    from torch.utils.data import DataLoader

    for split in ("id_val", "val"):
        subset = dataset.get_subset(split, transform=settings.image_transform())
        ids = np.asarray(subset.indices)
        rows = reference.loc[reference.split.eq(split)]
        if not np.array_equal(np.sort(ids), rows.index.sort_values()):
            raise ValueError(f"{split} IDs disagree with the historical predictions.")
        rows = rows.loc[ids]
        offset = 0
        with torch.inference_mode():
            for images, labels, _ in DataLoader(subset, batch_size=settings.BATCH_SIZE, shuffle=False):
                part = rows.iloc[offset:offset + len(labels)]
                if not np.array_equal(labels.numpy(), part.y_true):
                    raise ValueError(f"{split} labels disagree with the historical predictions.")
                probs = model(images.to(device)).softmax(dim=1).cpu()
                if not np.array_equal(probs.argmax(1).numpy(), part.layer4_fc):
                    return False
                if not np.allclose(probs[:, 1].numpy(), part.layer4_fc_p1, atol=1e-5, rtol=1e-5):
                    return False
                offset += len(labels)
        if offset != len(rows):
            raise ValueError(f"Incomplete validation pass on {split}.")
    return True


def restore_model(seed, base, dataset, device, settings):
    import os
    from tempfile import NamedTemporaryFile
    from pathlib import Path
    from importlib import import_module

    import torch
    from torch.utils.data import DataLoader
    from torchvision.models import resnet18

    csv = stage14.FILES[seed]
    reference = pd.read_csv(csv, usecols=["dataset_index", "split", "y_true", "layer4_fc", "layer4_fc_p1"])
    reference = reference.set_index("dataset_index", verify_integrity=True)
    model = resnet18(weights=None, num_classes=2).eval()
    expected = {name for name, _ in model.named_parameters() if name.startswith(("layer4.", "fc."))}
    original = csv.with_name("layer4_fc_update.pt")
    cache = RESULTS / f"17_recovered_seed_{seed}.pt"
    candidates = [original, cache]
    candidates.extend(sorted(stage14.ROOT.rglob("layer4_fc_update.pt")))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        print(f"Seed {seed}: checking {path}", flush=True)
        update = torch.load(path, map_location="cpu", weights_only=True)
        if set(update) != expected:
            continue
        model.load_state_dict({**base, **update}, strict=True)
        model.to(device)
        if matches_validation(model, reference, dataset, device, settings):
            print(f"Seed {seed}: historical validation predictions confirmed.", flush=True)
            return model
    print(f"Seed {seed}: rebuilding the missing Layer4 update (one training epoch)...", flush=True)
    stage11 = import_module("11_compare_linear_probe_vs_layer4")
    torch.manual_seed(seed)
    model.load_state_dict(base)
    model.to(device).requires_grad_(False).eval()
    model.fc.requires_grad_(True)
    model.layer4.requires_grad_(True)
    optimizer = torch.optim.Adam([dict(params=model.fc.parameters(), lr=stage11.HEAD_LR),
                                  dict(params=model.layer4.parameters(), lr=stage11.LAYER4_LR)])
    train = dataset.get_subset("train", transform=settings.image_transform())
    loader = DataLoader(train, batch_size=settings.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for batch, (images, labels, _) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        if batch == 1 or batch % 100 == 0 or batch == len(loader):
            print(f"Seed {seed}: training batch {batch}/{len(loader)}", flush=True)
    if not matches_validation(model, reference, dataset, device, settings):
        raise RuntimeError(f"Seed {seed}: rebuilt weights differ from {csv}. "
                           "Restore the original run's layer4_fc_update.pt to " + str(original))
    update = {k: p.detach().cpu() for k, p in model.named_parameters() if k in expected}
    with NamedTemporaryFile(dir=RESULTS, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(update, temp)
        os.replace(temp, cache)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Seed {seed}: verified and saved {cache}", flush=True)
    return model.eval()


def infer_test(data, seeds):
    import torch
    from torch.utils.data import DataLoader
    import settings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Restoring Layer4 models on {device}...", flush=True)
    base = torch.load(settings.MODEL, map_location="cpu", weights_only=True)
    if hasattr(settings, "load_camelyon17"):
        dataset = settings.load_camelyon17()
    else:
        from wilds import get_dataset
        dataset = get_dataset(dataset="camelyon17", root_dir=str(settings.DATA), download=False)
    models = {seed: restore_model(seed, base, dataset, device, settings) for seed in seeds}
    subset = dataset.get_subset("test", transform=settings.image_transform())
    ids = np.asarray(subset.indices)
    if not np.array_equal(np.sort(ids), data.index):
        raise ValueError("Test split IDs disagree with hospital 2 metadata.")
    loader = DataLoader(subset, batch_size=settings.BATCH_SIZE, shuffle=False)
    chunks = {s: [] for s in seeds}
    offset = 0
    with torch.inference_mode():
        for batch, (images, labels, _) in enumerate(loader, 1):
            batch_ids = ids[offset:offset+len(labels)]
            if not np.array_equal(labels.numpy(), data.loc[batch_ids, "tumor"]):
                raise ValueError("Test loader and metadata labels disagree.")
            images = images.to(device)
            for seed, model in models.items():
                logits = model(images)
                chunks[seed].append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            offset += len(labels)
            if batch == 1 or batch % 100 == 0 or batch == len(loader):
                print(f"Test inference | {offset:,}/{len(ids):,} patches", flush=True)
    order = np.argsort(ids)
    runs = {s: np.concatenate(parts)[order].astype(float) for s, parts in chunks.items()}
    if not all(np.isfinite(z).all() for z in runs.values()):
        raise ValueError("Non-finite test logits.")
    return runs


def evaluate_final(data, runs, temps, protocol):
    patients = data.patient.to_numpy()
    y = data.tumor.to_numpy(dtype=int)
    rng = np.random.default_rng(protocol["split_seed"])
    unique = np.unique(patients)
    if len(unique) <= protocol["calibration_patients"]:
        raise ValueError("Need at least one separate evaluation patient.")
    calibration = rng.choice(unique, protocol["calibration_patients"], replace=False)
    eligible = np.isin(patients, calibration)
    pool = np.flatnonzero(eligible)
    budget = protocol["budget"]
    if protocol["method"] == "uniform_128":
        pos = rng.choice(pool, budget, replace=False)
    else:
        pos = balanced_draw(pool, patients, budget, rng)
    used = np.zeros(len(data), dtype=bool)
    used[pos] = True
    manifest = pd.DataFrame(dict(dataset_index=data.index, patient=patients,
        role=np.where(eligible, np.where(used, "fit", "unused_calibration_patient"), "evaluate")))
    rows = []
    for seed, z in runs.items():
        pred = (z > 0).astype(int)
        methods = {"raw": 1.0, "source": temps[seed], "target": stage14.fit_temperature(z[pos], y[pos])}
        for patient in np.unique(patients[~eligible]):
            test = patients == patient
            for method, t in methods.items():
                metrics = stage14.evaluate(z[test], y[test], pred[test], t)
                rows.append(dict(seed=seed, patient=patient, method=method, temperature=t, **metrics))
    return manifest, pd.DataFrame(rows)


def main():
    protocol = json.loads((RESULTS / "16_final_protocol.json").read_text(encoding="utf-8"))
    if (protocol["hospital"] != 2 or protocol["model"] != "layer4_fc" or
            protocol["budget"] != 128 or protocol["calibration_patients"] != 2 or
            protocol["split_seed"] != 1701 or protocol["seeds"] != list(stage14.FILES) or
            protocol["method"] not in {"uniform_128", "balanced_128"}):
        raise ValueError("Unexpected final protocol. Check the stage 16 output.")
    temps = source_temperatures()
    data = read_hospital(2)
    runs = infer_test(data, protocol["seeds"])
    manifest, scores = evaluate_final(data, runs, temps, protocol)
    group = scores.groupby(["seed", "method"], sort=False)
    summary = group[["nll","brier","ece","gap_95_99","accuracy"]].mean()
    summary["patients"] = group.size()
    summary["patches"] = group.patches.sum()
    summary["patients_with_95_99"] = group.gap_95_99.count()
    manifest.to_csv(RESULTS / "17_patient_split.csv.gz", index=False)
    scores.to_csv(RESULTS / "17_patient_metrics.csv", index=False)
    summary.to_csv(RESULTS / "17_final_summary.csv")
    fig, axes = plt.subplots(1, len(runs), figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, seed in zip(axes, runs):
        values = scores.query("seed == @seed").pivot(index="patient", columns="method", values="nll")
        diff = values[["raw","target"]].sub(values.source, axis=0)
        diff.plot.bar(ax=ax, rot=0, color=["#526b86","#14796e"])
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(title=f"Seed {seed}", xlabel="Evaluation patient")
    axes[0].set_ylabel("NLL minus source-calibrated NLL")
    fig.suptitle("Hospital 2 | Same held-out patients for all methods")
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "17_final_hospital.png", dpi=180)
    plt.close(fig)
    print(summary.round(5).to_string())


if __name__ == "__main__":
    main()
