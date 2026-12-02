"""Shared patient-level comparisons for stages 15 to 17."""
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

stage14 = import_module("14_compare_source_target_calibration")
RESULTS, ASSETS = stage14.RESULTS, stage14.ASSETS
REPEATS = 30
DRAW_SEED = 1501


def read_hospital(center):
    metadata = pd.read_csv(stage14.METADATA, usecols=["patient", "center", "tumor"],
                           dtype={"patient": str})
    data = metadata.loc[metadata.center.eq(center)].copy()
    if data.patient.isna().any() or data.patient.nunique() < 2 or not data.tumor.isin([0, 1]).all():
        raise ValueError(f"Incomplete patient IDs or labels in hospital {center}.")
    return data


def source_temperatures():
    table = pd.read_csv(RESULTS / "13_temperature_metrics.csv")
    temps = table.query("split == 'id_val' and mode == 'after'").set_index("seed", verify_integrity=True)
    t = temps.loc[list(stage14.FILES), "temperature"]
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Invalid source temperature.")
    return t


def validation_logits(data):
    runs = {}
    for seed, path in stage14.FILES.items():
        frame = pd.read_csv(path, usecols=["dataset_index", "split", "y_true", "layer4_fc_p1", "layer4_fc"])
        val = frame.query("split == 'val'").set_index("dataset_index", verify_integrity=True).sort_index()
        p = val.layer4_fc_p1
        if not val.index.equals(data.index) or not np.array_equal(val.y_true, data.tumor):
            raise ValueError(f"Seed {seed}: validation IDs or labels disagree with metadata.")
        if not p.between(0, 1).all() or not val.layer4_fc.isin([0, 1]).all():
            raise ValueError(f"Seed {seed}: invalid predictions.")
        if ((p != 0.5) & (val.layer4_fc != (p > 0.5))).any():
            raise ValueError(f"Seed {seed}: predicted classes disagree with probabilities.")
        p = np.clip(p.to_numpy(), 1e-12, 1 - 1e-12)
        runs[seed] = (np.log(p) - np.log1p(-p), val.layer4_fc.to_numpy())
    return runs


def balanced_draw(pool, patients, budget, rng):
    # Round-robin quotas differ by at most one unless a patient runs out.
    groups = [rng.permutation(pool[patients[pool] == pid]) for pid in rng.permutation(np.unique(patients[pool]))]
    if sum(map(len, groups)) < budget:
        raise ValueError("Too few calibration patches.")
    selected = []
    for rank in range(budget):
        for group in groups:
            if rank < len(group):
                selected.append(group[rank])
                if len(selected) == budget:
                    return np.asarray(selected)


def run_development(stage):
    data = read_hospital(1)
    patients, y = data.patient.to_numpy(), data.tumor.to_numpy(dtype=int)
    runs, temps = validation_logits(data), source_temperatures()
    rows, manifests = [], []
    for fold, patient in enumerate(sorted(set(patients))):
        test, pool = np.flatnonzero(patients == patient), np.flatnonzero(patients != patient)
        source = {s: stage14.nll(z[test] / temps[s], y[test]) for s, (z, _) in runs.items()}
        for repeat in range(1, REPEATS + 1):
            rng = np.random.default_rng([DRAW_SEED, fold, repeat])
            draw = rng.choice(pool, 512, replace=False)
            choices = {"uniform_128": draw[:128]}
            if stage == 15:
                choices["uniform_512"] = draw
                recorded = {"uniform": draw}
            else:
                choices["balanced_128"] = balanced_draw(pool, patients, 128, rng)
                recorded = choices
            for name, pos in recorded.items():
                manifests.append(pd.DataFrame(dict(patient=patient, repeat=repeat, design=name,
                    rank=np.arange(1, len(pos)+1), dataset_index=data.index.to_numpy()[pos],
                    calibration_patient=patients[pos])))
            for seed, (z, pred) in runs.items():
                for method, pos in choices.items():
                    t = stage14.fit_temperature(z[pos], y[pos])
                    scores = stage14.evaluate(z[test], y[test], pred[test], t)
                    rows.append(dict(seed=seed, patient=patient, repeat=repeat, method=method,
                                     temperature=t, source_nll=source[seed], **scores))
        print(f"Hospital 1 | patient {patient} | {REPEATS} paired draws complete", flush=True)

    scores = pd.DataFrame(rows)
    scores["delta_vs_source"] = scores.nll - scores.source_nll
    prefix = f"{stage}_"
    scores.to_csv(RESULTS / (prefix + "patient_metrics.csv"), index=False)
    pd.concat(manifests).to_csv(RESULTS / (prefix + "samples.csv.gz"), index=False)
    # First average patients equally, then compare paired designs within each draw.
    group = scores.groupby(["seed", "repeat", "method"])
    per_draw = group[["nll", "source_nll", "brier", "ece", "gap_95_99"]].mean().reset_index()
    per_draw.to_csv(RESULTS / (prefix + "draw_metrics.csv"), index=False)
    paired = per_draw.pivot(index=["seed","repeat"], columns="method", values="nll")
    other = "uniform_512" if stage == 15 else "balanced_128"
    paired["difference"] = paired[other] - paired.uniform_128
    baseline = per_draw.query("method == 'uniform_128'").set_index(["seed","repeat"]).source_nll
    paired["uniform128_beats_source"] = paired.uniform_128 < baseline
    summary = paired.groupby("seed").agg(
        mean_uniform128_nll=("uniform_128","mean"), mean_alternative_nll=(other,"mean"),
        repetitions=("difference","size"), alternative_wins=("difference",lambda x: (x < 0).sum()),
        uniform128_beats_source=("uniform128_beats_source","sum"),
        median_difference=("difference","median"), p10=("difference",lambda x: x.quantile(.1)),
        p90=("difference",lambda x: x.quantile(.9)))
    summary.to_csv(RESULTS / (prefix + "comparison.csv"))
    print(summary.round(5).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for seed, g in paired.reset_index().groupby("seed"):
        axes[0].plot(g.repeat, g.difference, marker=".", linewidth=.9, label=f"Seed {seed}")
    axes[0].axhline(0, color="grey", linestyle="--")
    axes[0].legend()
    axes[0].set(xlabel="Paired draw", ylabel="Patient-mean NLL difference",
                title=f"{other} minus uniform_128")
    rates = scores.assign(win=scores.delta_vs_source < 0).groupby(["patient","method"]).win.mean().unstack()
    (100 * rates).plot.bar(ax=axes[1], color=["#177f78","#ba6436"], rot=0)
    axes[1].set(ylabel="Draws × seeds with lower NLL (%)", xlabel="Held-out patient",
                title="Improvement over source calibration", ylim=(0, 105))
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / (prefix + "patient_comparison.png"), dpi=180)
    plt.close(fig)
    return per_draw
