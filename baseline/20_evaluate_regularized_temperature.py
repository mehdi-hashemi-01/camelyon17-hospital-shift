"""Post-hoc hospital 2 comparison on the saved stage 18 and stage 17 samples."""
from importlib import import_module
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibration_study import ASSETS, RESULTS, source_temperatures, stage14

fit_temperature = import_module("19_stabilize_few_shot_temperature").fit_temperature
PENALTY = 0.01
KEY = ["patient_a", "patient_b", "repeat", "seed"]


def evaluate_pair(data, positions, samples, repeat, temps):
    a, b = sorted(samples)
    ids = np.concatenate([samples[a], samples[b]])
    fit = data.index.get_indexer(ids)
    if (fit < 0).any() or len(set(ids)) != 128:
        raise ValueError("Invalid calibration patch IDs.")
    for patient in (a, b):
        if len(samples[patient]) != 64 or not data.loc[samples[patient], "patient"].eq(patient).all():
            raise ValueError("Expected 64 patches from each calibration patient.")
    rows = []
    y = data.tumor.to_numpy(dtype=int)
    for seed, source_t in temps.items():
        z = data[f"logit_{seed}"].to_numpy()
        errors = int(((z[fit] > 0) != y[fit]).sum())
        plain = fit_temperature(z[fit], y[fit], source_t, 0)
        regularized = fit_temperature(z[fit], y[fit], source_t, PENALTY)
        for patient, idx in positions.items():
            if patient in samples:
                continue
            src = stage14.nll(z[idx] / source_t, y[idx])
            old = stage14.nll(z[idx] / plain, y[idx])
            new = stage14.nll(z[idx] / regularized, y[idx])
            rows.append(dict(patient_a=a, patient_b=b, repeat=repeat, seed=seed, held_out=patient,
                             patches=len(idx), fit_errors=errors, temperature=plain,
                             regularized_temperature=regularized, source_nll=src, target_nll=old,
                             regularized_nll=new, delta_vs_target=new-old, delta_vs_source=new-src))
    return rows


def replay_check(actual, reference, keys, columns):
    left = actual.set_index(keys, verify_integrity=True).sort_index()
    right = reference.set_index(keys, verify_integrity=True).sort_index()
    if not left.index.equals(right.index):
        raise ValueError("Replay IDs differ from the saved evaluation.")
    for col in columns:
        if not np.allclose(left[col], right[col], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Historical replay failed for {col}.")


def original_experiment(data, positions, temps):
    split = pd.read_csv(RESULTS / "17_patient_split.csv.gz", dtype={"patient": str})
    split = split.set_index("dataset_index", verify_integrity=True).sort_index()
    if not split.patient.equals(data.patient):
        raise ValueError("Stage 17 split and cached logits disagree.")
    samples = {p: g.index.to_numpy() for p, g in split.query("role == 'fit'").groupby("patient")}
    if set(samples) != {"044", "051"} or not split.role.eq("evaluate").equals(~data.patient.isin(samples)):
        raise ValueError("Unexpected stage 17 evaluation split.")
    scores = pd.DataFrame(evaluate_pair(data, positions, samples, 0, temps))
    ref = pd.read_csv(RESULTS / "17_patient_metrics.csv", dtype={"patient": str})
    ref = ref.rename(columns={"patient": "held_out"})
    for method, name in [("source", "source_nll"), ("target", "target_nll")]:
        expected = ref[ref.method == method].rename(columns={"nll": name})
        replay_check(scores, expected, ["seed", "held_out"], ["patches", name])
    return scores


def summarize(group):
    fits = group.drop_duplicates(KEY)
    row = dict(fits=len(fits), patient_evaluations=len(group), source_nll=group.source_nll.mean())
    for method, column, temp in [("target", "target_nll", "temperature"),
                                 ("regularized", "regularized_nll", "regularized_temperature")]:
        delta = group[column] - group.source_nll
        row[method + "_nll"] = group[column].mean()
        row[method + "_p95_vs_source"] = delta.quantile(.95)
        row[method + "_worst_vs_source"] = delta.max()
        row[method + "_median_t"] = fits[temp].median()
        row[method + "_bound_hits"] = int((np.abs(np.log(fits[temp])) >= 5 - 1e-4).sum())
    return row


def main():
    data = pd.read_csv(RESULTS / "18_hospital2_logits.csv.gz", dtype={"patient": str},
                       float_precision="round_trip").set_index("dataset_index", verify_integrity=True).sort_index()
    temps = source_temperatures()
    positions = {p: np.flatnonzero(data.patient == p) for p in sorted(data.patient.unique())}
    if len(positions) != 9 or not data.tumor.isin([0, 1]).all():
        raise ValueError("Expected nine hospital 2 patients and binary labels.")
    original = original_experiment(data, positions, temps)
    print("Stage 17 replay passed. Evaluating the 36 pairs...", flush=True)
    draws = pd.read_csv(RESULTS / "18_sample_ids.csv.gz", dtype={"patient": str})
    if set(draws.repeat) != set(range(1, 31)):
        raise ValueError("Expected the 30 saved stage 18 draws.")
    rows = []
    for repeat, part in draws.groupby("repeat"):
        samples = {p: g.dataset_index.to_numpy() for p, g in part.groupby("patient")}
        if set(samples) != set(positions):
            raise ValueError(f"Incomplete patient list in draw {repeat}.")
        for a, b in combinations(sorted(samples), 2):
            rows.extend(evaluate_pair(data, positions, {a: samples[a], b: samples[b]}, repeat, temps))
        print(f"Draw {repeat}/30 complete", flush=True)
    scores = pd.DataFrame(rows)
    reference = pd.read_csv(RESULTS / "18_patient_metrics.csv.gz",
                            dtype={k: str for k in ["patient_a", "patient_b", "held_out"]})
    replay_check(scores, reference, KEY + ["held_out"], ["temperature","patches","source_nll","target_nll"])
    summary = pd.DataFrame.from_dict({
        "all": summarize(scores),
        "zero_errors": summarize(scores[scores.fit_errors == 0]),
        "one_or_more_errors": summarize(scores[scores.fit_errors > 0])}, orient="index")
    summary.index.name = "calibration_group"
    scores.to_csv(RESULTS / "20_patient_metrics.csv.gz", index=False)
    original.to_csv(RESULTS / "20_original_pair.csv", index=False)
    summary.to_csv(RESULTS / "20_stability_summary.csv")
    print("Stage 18 replay passed. Results at fixed lambda = 0.01:")
    print(summary.round(5).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, group, title in zip(axes, [scores, original], ["All eligible pairs", "Original stage 17 draw"]):
        means = group.groupby("held_out").delta_vs_target.mean()
        means.plot.bar(ax=ax, rot=0, color=["#17796e" if v < 0 else "#bd643a" for v in means])
        ax.axhline(0, color="grey", linewidth=.8)
        ax.set(title=title, xlabel="Evaluation patient", ylabel="Regularized minus plain target NLL")
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "20_regularized_temperature.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
