"""Choose the sampling design on hospital 1 before opening hospital 2."""
import json

from calibration_study import RESULTS, run_development, stage14


def main():
    draws = run_development(16)
    means = draws.groupby("method").nll.mean()
    # Fix the affordable budget in advance. Ties favor simple uniform sampling.
    method = "balanced_128" if means.balanced_128 < means.uniform_128 else "uniform_128"
    protocol = dict(model="layer4_fc", seeds=list(stage14.FILES), budget=128, method=method,
                    development_mean_nll=means.to_dict(), hospital=2, split_seed=1701,
                    calibration_patients=2, primary_metric="equal-patient NLL",
                    evaluation="All remaining patients; raw, source and adapted on identical IDs")
    path = RESULTS / "16_final_protocol.json"
    path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Hospital 2 protocol saved: {method}, 128 patches from two patients.")


if __name__ == "__main__":
    main()
