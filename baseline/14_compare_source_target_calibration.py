"""Compare source and few-shot target temperature scaling on unseen patients."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
METADATA = ROOT / "baseline/data/camelyon17_v1.0/metadata.csv"
STAGE11 = "11_compare_linear_probe_vs_layer4"
STAGE12 = RESULTS / "12_check_layer4_reproducibility/ddca683511606d13"
FILES = {
    42: RESULTS / STAGE11 / "20261130_092356_669873/paired_predictions.csv",
    11: STAGE12 / "seed_11/results" / STAGE11 / "20261130_095052_479854/paired_predictions.csv",
    23: STAGE12 / "seed_23/results" / STAGE11 / "20261130_095714_519435/paired_predictions.csv",
}
BUDGETS = (128, 512)
SAMPLING_SEED = 1401
BIN_CUTS = [0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def nll(z, y):
    return np.logaddexp(0, (1 - 2 * y) * z).mean()


def fit_temperature(z, y):
    fit = minimize_scalar(lambda log_t: nll(z / np.exp(log_t), y),
                          bounds=(-5, 5), method="bounded")
    if not fit.success:
        raise RuntimeError("Temperature fitting failed.")
    return np.exp(fit.x)


def evaluate(z, y, predicted, temperature):
    scaled = z / temperature
    prob = expit(scaled)
    confidence = np.maximum(prob, 1 - prob)
    correct = predicted == y
    bins = np.searchsorted(BIN_CUTS, confidence, side="right")
    # Summing the absolute residual in each bin gives patch-weighted ECE.
    ece = np.abs(np.bincount(bins, weights=confidence - correct)).sum() / len(y)
    high = (confidence >= 0.95) & (confidence < 0.99)
    return dict(nll=nll(scaled, y), brier=np.mean((prob - y) ** 2), ece=ece,
                patches=len(y), accuracy=correct.mean(), count_95_99=int(high.sum()),
                gap_95_99=(confidence[high] - correct[high]).mean() if high.any() else np.nan)


def main():
    print("[1/3] Reading hospital 1 patient IDs and stage 13 temperatures...", flush=True)
    metadata = pd.read_csv(METADATA, usecols=["patient", "center", "tumor"], dtype={"patient": str})
    target = metadata.loc[metadata.center == 1]
    if target.patient.isna().any() or target.patient.nunique() < 2:
        raise ValueError("Hospital 1 needs complete IDs and at least two distinct patients.")
    ids = target.index.to_numpy()
    patients = target.patient.to_numpy()
    y = target.tumor.to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid metadata labels.")
    temps = pd.read_csv(RESULTS / "13_temperature_metrics.csv")
    temps = temps.query("split == 'id_val' and mode == 'after'").set_index("seed", verify_integrity=True)

    folds, manifest = [], []
    rng = np.random.default_rng(SAMPLING_SEED)
    for patient in sorted(set(patients)):
        test = np.flatnonzero(patients == patient)
        pool = np.flatnonzero(patients != patient)
        if len(pool) < max(BUDGETS):
            raise ValueError(f"Too few calibration patches outside patient {patient}.")
        sample = rng.choice(pool, size=max(BUDGETS), replace=False)
        folds.append((patient, test, sample))
        manifest.append(pd.DataFrame(dict(held_out_patient=patient, rank=np.arange(1, len(sample) + 1),
                                          dataset_index=ids[sample], calibration_patient=patients[sample],
                                          y_true=y[sample])))

    print(f"[2/3] Evaluating {len(folds)} patients on {len(ids):,} target patches...", flush=True)
    rows = []
    for seed, path in FILES.items():
        data = pd.read_csv(path, usecols=["dataset_index", "split", "y_true", "layer4_fc_p1", "layer4_fc"])
        data = data.query("split == 'val'").set_index("dataset_index", verify_integrity=True).sort_index()
        if not np.array_equal(data.index, ids) or not np.array_equal(data.y_true, y):
            raise ValueError(f"Seed {seed}: target IDs or labels disagree with official metadata.")
        p = data.layer4_fc_p1.to_numpy()
        predicted = data.layer4_fc.to_numpy()
        if not data.layer4_fc_p1.between(0, 1).all() or not np.isin(predicted, [0, 1]).all():
            raise ValueError(f"Seed {seed}: invalid probabilities or predictions.")
        if np.any((p != 0.5) & (predicted != (p > 0.5))):
            raise ValueError(f"Seed {seed}: probability and predicted class disagree.")
        p = np.clip(p, 1e-12, 1 - 1e-12)
        z = np.log(p) - np.log1p(-p)
        source_t = temps.loc[seed, "temperature"]
        if not np.isfinite(source_t) or source_t <= 0:
            raise ValueError(f"Seed {seed}: invalid source temperature.")
        for patient, test, sample in folds:
            methods = {"raw": 1.0, "source": source_t}
            for budget in BUDGETS:
                fit_ids = sample[:budget]
                methods[f"target_{budget}"] = fit_temperature(z[fit_ids], y[fit_ids])
            for method, t in methods.items():
                rows.append(dict(seed=seed, patient=patient, method=method, temperature=t,
                                 **evaluate(z[test], y[test], predicted[test], t)))
        print(f"  Seed {seed} complete", flush=True)

    print("[3/3] Saving patient comparisons and figure...", flush=True)
    scores = pd.DataFrame(rows)
    source = scores.query("method == 'source'").set_index(["seed", "patient"]).nll
    scores["delta_nll_vs_source"] = scores.nll - scores.join(source.rename("source_nll"),
                                                            on=["seed", "patient"]).source_nll
    summary = scores.groupby(["seed", "method"], sort=False).agg(
        patients=("patient", "size"), mean_patient_nll=("nll", "mean"),
        mean_patient_brier=("brier", "mean"), mean_patient_ece=("ece", "mean"),
        mean_patient_gap_95_99=("gap_95_99", "mean"),
        patients_with_95_99=("gap_95_99", "count"), patches_95_99=("count_95_99", "sum"),
        delta_nll_vs_source=("delta_nll_vs_source", "mean"),
        patients_lower_nll=("delta_nll_vs_source", lambda x: (x < 0).sum()))
    scores.to_csv(RESULTS / "14_patient_metrics.csv", index=False)
    summary.to_csv(RESULTS / "14_calibration_summary.csv")
    pd.concat(manifest).to_csv(RESULTS / "14_calibration_samples.csv", index=False)

    fig, axes = plt.subplots(1, len(FILES), figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, seed in zip(axes, FILES):
        part = scores.query("seed == @seed and method != 'source'")
        values = part.pivot(index="patient", columns="method", values="delta_nll_vs_source")
        values = values[["raw", "target_128", "target_512"]]
        for patient, row in values.iterrows():
            ax.plot(range(3), row, color="#77949d", alpha=0.55, linewidth=1)
        ax.axhline(0, color="#555555", linestyle="--", label="Source")
        ax.plot(range(3), values.mean(), "o-", color="#b34826", linewidth=2.5, label="Patient mean")
        ax.set_xticks(range(3), ["Raw", "Target 128", "Target 512"])
        ax.set_title(f"Seed {seed}")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Held-out NLL minus source NLL")
    axes[-1].legend()
    fig.suptitle("Hospital 1 | Each thin line represents one held-out patient")
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "14_patient_nll.png", dpi=180)
    plt.close(fig)
    print(summary.round(5).to_string())


if __name__ == "__main__":
    main()
