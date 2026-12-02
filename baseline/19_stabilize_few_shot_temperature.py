"""Patient-held-out comparison of temperature scaling methods at hospital 1."""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from calibration_study import ASSETS, RESULTS, read_hospital, source_temperatures, stage14, validation_logits

PENALTIES = (0.001, 0.01, 0.1, 1.0)
REPEATS = 30
DRAW_SEED = 1901


def fit_temperature(z, y, source_t, penalty):
    if penalty == 0:
        return stage14.fit_temperature(z, y)
    center = np.log(source_t)

    def loss(log_t):
        return stage14.nll(z / np.exp(log_t), y) + penalty * (log_t - center) ** 2

    fit = minimize_scalar(loss, method="bounded", bounds=(-5, 5))
    if not fit.success:
        raise RuntimeError("Penalized temperature fit failed.")
    return np.exp(fit.x)


def score_candidates(data):
    runs = validation_logits(data)
    temps = source_temperatures()
    y = data.tumor.to_numpy(dtype=int)
    patients = sorted(data.patient.unique())
    positions = {p: np.flatnonzero(data.patient == p) for p in patients}
    if len(patients) < 4 or min(map(len, positions.values())) < 64:
        raise ValueError("Need four distinct patients and 64 patches per patient.")
    source = {(s, p): stage14.nll(z[idx] / temps[s], y[idx])
              for s, (z, _) in runs.items() for p, idx in positions.items()}
    rng = np.random.default_rng(DRAW_SEED)
    rows, draws = [], []
    for repeat in range(1, REPEATS + 1):
        samples = {}
        for p, idx in positions.items():
            samples[p] = rng.choice(idx, 64, replace=False)
            draws.append(pd.DataFrame(dict(repeat=repeat, patient=p, dataset_index=data.index[samples[p]])))
        for a, b in combinations(patients, 2):
            fit = np.concatenate([samples[a], samples[b]])
            for seed, (z, pred) in runs.items():
                errors = int(np.sum(pred[fit] != y[fit]))
                for penalty in (0.0, *PENALTIES):
                    t = fit_temperature(z[fit], y[fit], temps[seed], penalty)
                    for patient, idx in positions.items():
                        if patient in (a, b):
                            continue
                        rows.append((a, b, patient, repeat, seed, errors, penalty, t,
                                     stage14.nll(z[idx] / t, y[idx]), source[seed, patient]))
        print(f"Hospital 1 | draw {repeat}/{REPEATS} complete", flush=True)
    columns = ["patient_a", "patient_b", "held_out", "repeat", "seed", "calibration_errors",
               "penalty", "temperature", "nll", "source_nll"]
    return pd.DataFrame(rows, columns=columns), pd.concat(draws, ignore_index=True)


def select_methods(candidates, temps):
    outputs, choices = [], []
    positive = candidates[candidates.penalty > 0]
    for patient in sorted(candidates.held_out.unique()):
        # Exclude this patient from both sides of every inner validation comparison.
        inner = positive[(positive.patient_a != patient) & (positive.patient_b != patient)
                         & (positive.held_out != patient)]
        means = inner.groupby("penalty").nll.mean()
        best = means.idxmin()
        for penalty, score in means.items():
            choices.append((patient, penalty, score, penalty == best))
        outer = candidates[candidates.held_out == patient]
        plain = outer[outer.penalty == 0].copy()
        regularized = outer[outer.penalty == best].copy()
        baseline = plain.copy()
        baseline["temperature"] = baseline.seed.map(temps)
        baseline["nll"] = baseline.source_nll
        baseline["penalty"] = np.nan
        outputs.extend([baseline.assign(method="source"), plain.assign(method="target"),
                        regularized.assign(method="regularized")])
    scores = pd.concat(outputs, ignore_index=True)
    scores["delta_vs_source"] = scores.nll - scores.source_nll
    scores["near_bound"] = np.abs(np.log(scores.temperature)) >= 5 - 1e-4
    choices = pd.DataFrame(choices, columns=["held_out", "penalty", "inner_mean_nll", "selected"])
    return scores, choices


def save_results(scores, choices, draws):
    scores.to_csv(RESULTS / "19_patient_metrics.csv.gz", index=False)
    choices.to_csv(RESULTS / "19_penalty_selection.csv", index=False)
    draws.to_csv(RESULTS / "19_sample_ids.csv.gz", index=False)
    # Risk is measured per held-out patient, pair, draw and seed.
    summary = scores.groupby("method", sort=False).agg(
        mean_patient_nll=("nll", "mean"), mean_delta=("delta_vs_source", "mean"),
        p95_delta=("delta_vs_source", lambda x: x.quantile(.95)),
        worst_delta=("delta_vs_source", "max"))
    # Count distinct fits, since several patients can share the same fitted T.
    fits = scores.drop_duplicates(["method", "patient_a", "patient_b", "repeat", "seed", "penalty"])
    summary["distinct_target_fits"] = fits.groupby("method").size()
    summary["bound_hits"] = fits.groupby("method").near_bound.sum()
    summary.loc["source", ["distinct_target_fits", "bound_hits"]] = np.nan
    summary.to_csv(RESULTS / "19_stability_summary.csv")
    print(summary.round(5).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    means = scores.groupby(["held_out", "method"]).delta_vs_source.mean().unstack()
    means[["target", "regularized"]].plot.bar(ax=axes[0], rot=0, color=["#b96842", "#19796f"])
    axes[0].set(xlabel="Held-out patient", ylabel="Mean NLL minus source NLL")
    summary.loc[["target", "regularized"], ["p95_delta", "worst_delta"]].T.plot.bar(
        ax=axes[1], rot=0, color=["#b96842", "#19796f"])
    axes[1].set(xticklabels=["95th percentile", "Worst observed"], ylabel="NLL minus source NLL")
    for ax in axes:
        ax.axhline(0, color="grey", linewidth=.8)
    fig.suptitle("Hospital 1 | Calibration with 64 labeled patches from each of two patients")
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "19_temperature_stability.png", dpi=180)
    plt.close(fig)


def main():
    data = read_hospital(1)
    candidates, draws = score_candidates(data)
    scores, choices = select_methods(candidates, source_temperatures())
    save_results(scores, choices, draws)


if __name__ == "__main__":
    main()
