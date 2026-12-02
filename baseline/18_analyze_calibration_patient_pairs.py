"""Post-hoc sensitivity to the calibration patient pair at hospital 2."""
from importlib import import_module
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibration_study import ASSETS, RESULTS, read_hospital, source_temperatures, stage14

SEEDS = (42, 11, 23)
REPEATS = 30
PER_PATIENT = 64
DRAW_SEED = 1801
CACHE = RESULTS / "18_hospital2_logits.csv.gz"


def load_predictions(data):
    if CACHE.is_file():
        print("Reading cached hospital 2 logits...", flush=True)
        cached = pd.read_csv(CACHE, dtype={"patient": str}, float_precision="round_trip")
        cached = cached.set_index("dataset_index", verify_integrity=True).sort_index()
        if not cached[["patient", "tumor"]].equals(data[["patient", "tumor"]]):
            raise ValueError(f"Cached IDs or labels disagree with metadata: {CACHE}")
        runs = {seed: cached[f"logit_{seed}"].to_numpy() for seed in SEEDS}
    else:
        print("Exporting hospital 2 logits using the stage 17 models...", flush=True)
        runs = import_module("17_evaluate_final_hospital").infer_test(data, SEEDS)
    if not all(np.isfinite(z).all() for z in runs.values()):
        raise ValueError("Non-finite hospital 2 logits.")
    return runs


def check_stage17(data, runs, temps, split, previous):
    split = split.set_index("dataset_index", verify_integrity=True).sort_index()
    if not split.patient.equals(data.patient):
        raise ValueError("Stage 17 patch IDs or patients disagree with metadata.")
    fit = split.role.eq("fit")
    counts = split.loc[fit, "patient"].value_counts()
    if len(counts) != 2 or not counts.eq(PER_PATIENT).all():
        raise ValueError("Expected 64 saved calibration patches from each of two patients.")
    on_eval = ~data.patient.isin(counts.index)
    if not split.role.eq("evaluate").equals(on_eval):
        raise ValueError("Stage 17 calibration and evaluation patients overlap or are incomplete.")
    prior = previous.set_index(["seed", "patient", "method"], verify_integrity=True)
    y = data.tumor.to_numpy(dtype=int)
    for seed, z in runs.items():
        target = stage14.fit_temperature(z[fit], y[fit])
        for patient in sorted(data.loc[on_eval, "patient"].unique()):
            test = data.patient.eq(patient)
            for method, t in (("raw", 1.0), ("source", temps[seed]), ("target", target)):
                row = prior.loc[(seed, patient, method)]
                values = [t, stage14.nll(z[test] / t, y[test])]
                if row.patches != test.sum() or not np.allclose(
                        values, [row.temperature, row.nll], atol=1e-6, rtol=1e-5):
                    raise ValueError(f"Stage 17 mismatch: seed {seed}, patient {patient}, {method}.")
    print("Stage 17 replay passed for all seven held-out patients.", flush=True)


def analyze_pairs(data, runs, temps):
    patients = sorted(data.patient.unique())
    positions = {p: np.flatnonzero(data.patient == p) for p in patients}
    if len(patients) != 9 or min(map(len, positions.values())) < PER_PATIENT:
        raise ValueError("Expected nine hospital 2 patients with at least 64 patches each.")
    y = data.tumor.to_numpy(dtype=int)
    source = {(s, p): stage14.nll(z[idx] / temps[s], y[idx])
              for s, z in runs.items() for p, idx in positions.items()}
    rng = np.random.default_rng(DRAW_SEED)
    rows, draws = [], []
    for repeat in range(1, REPEATS + 1):
        # A patient's sample is shared by every pair and seed in this repeat.
        samples = {}
        for p, idx in positions.items():
            samples[p] = rng.choice(idx, size=PER_PATIENT, replace=False)
            draws.append(pd.DataFrame(dict(repeat=repeat, patient=p, dataset_index=data.index[samples[p]])))
        for a, b in combinations(patients, 2):
            fit = np.concatenate([samples[a], samples[b]])
            for seed, z in runs.items():
                t = stage14.fit_temperature(z[fit], y[fit])
                for p, idx in positions.items():
                    if p in (a, b):
                        continue
                    target = stage14.nll(z[idx] / t, y[idx])
                    baseline = source[seed, p]
                    rows.append((a, b, p, repeat, seed, t, len(idx), baseline, target, target - baseline))
        print(f"Draw {repeat}/{REPEATS} | 36 pairs complete", flush=True)
    columns = ["patient_a","patient_b","held_out","repeat","seed","temperature",
               "patches","source_nll","target_nll","delta_nll"]
    return pd.DataFrame(rows, columns=columns), pd.concat(draws, ignore_index=True)


def save_results(scores, draws):
    scores.to_csv(RESULTS / "18_patient_metrics.csv.gz", index=False)
    draws.to_csv(RESULTS / "18_sample_ids.csv.gz", index=False)
    pair = ["patient_a", "patient_b"]
    # Each patient has equal weight. Average the three seeds within each draw.
    by_draw = scores.groupby(pair + ["repeat"]).delta_nll.mean()
    summary = by_draw.groupby(level=pair).agg(
        mean_delta="mean", median_delta="median", p10=lambda x: x.quantile(.1),
        p90=lambda x: x.quantile(.9), draws_with_lower_nll=lambda x: (x < 0).sum())
    summary.to_csv(RESULTS / "18_pair_summary.csv")
    cells = scores.groupby(pair + ["held_out"]).delta_nll.mean().unstack()
    values = cells.to_numpy()
    limit = max(float(np.nanmax(np.abs(values))), 1e-8)
    fig, ax = plt.subplots(figsize=(8, 11), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    image = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(cells.columns)), cells.columns)
    ax.set_yticks(range(len(cells)), [f"{a} + {b}" for a, b in cells.index], fontsize=8)
    ax.set(xlabel="Evaluation patient", ylabel="Calibration patients",
           title="Hospital 2 | Target NLL minus source NLL\nGrey cells mark the calibration pair")
    fig.colorbar(image, ax=ax, label="Mean NLL difference (below zero favors target)")
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "18_patient_pair_heatmap.png", dpi=180)
    plt.close(fig)
    print(f"{(summary.mean_delta < 0).sum()}/{len(summary)} pairs lowered mean patient NLL.")


def main():
    data = read_hospital(2)
    temps = source_temperatures()
    split = pd.read_csv(RESULTS / "17_patient_split.csv.gz", dtype={"patient": str})
    previous = pd.read_csv(RESULTS / "17_patient_metrics.csv", dtype={"patient": str})
    runs = load_predictions(data)
    check_stage17(data, runs, temps, split, previous)
    if not CACHE.is_file():
        frame = data[["patient", "tumor"]].copy()
        for seed, z in runs.items():
            frame[f"logit_{seed}"] = z
        tmp = CACHE.with_suffix(".tmp")
        frame.to_csv(tmp, index_label="dataset_index", compression="gzip")
        tmp.replace(CACHE)
    scores, draws = analyze_pairs(data, runs, temps)
    save_results(scores, draws)


if __name__ == "__main__":
    main()
