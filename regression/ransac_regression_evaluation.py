"""RANSAC paired bootstrap of the held-out RNA, CNA and RNA+CNA predictions."""

from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================================================
# SETTINGS
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PREDICTIONS_FILE = RESULTS / "ransac_regression_predictions.csv"
OUTPUT_FILE = RESULTS / "ransac_regression_bootstrap.csv"

SEED = 42
N_BOOTSTRAP = 20_000
CONFIDENCE = 0.95
SCENARIOS = ("RNA", "CNA", "RNA+CNA")
COMPARISONS = (("RNA+CNA", "RNA"), ("RNA+CNA", "CNA"), ("RNA", "CNA"))
METRICS = ("mae_tmb", "rmse_tmb", "mae_log", "rmse_log")
PREDICTION_COLUMNS = (
    "scenario", "sample_id", "patient_id", "y_true", "y_pred", "tmb_true", "tmb_pred"
)


# ==================================================================================
# LOAD AND ALIGN TEST PREDICTIONS
# ==================================================================================
def load_predictions():
    if not PREDICTIONS_FILE.is_file():
        raise FileNotFoundError(f"Run RANSAC's training script to generate {PREDICTIONS_FILE.name}.")

    predictions = pd.read_csv(PREDICTIONS_FILE, usecols=PREDICTION_COLUMNS)
    if predictions[["sample_id", "patient_id"]].isna().any().any():
        raise ValueError("Missing sample or patient IDs in test predictions.")

    aligned = {}
    for scenario in SCENARIOS:
        rows = predictions.loc[predictions["scenario"].eq(scenario)]
        if rows.empty:
            raise ValueError(f"No test predictions for {scenario}.")
        aligned[scenario] = rows.set_index("sample_id", verify_integrity=True).sort_index()

    reference = aligned["RNA"]
    for scenario, rows in aligned.items():
        if not rows.index.equals(reference.index):
            raise ValueError(f"{scenario} and RNA have different test samples.")
        if not rows["patient_id"].equals(reference["patient_id"]):
            raise ValueError(f"Patient IDs differ between {scenario} and RNA.")
        values = rows[["y_true", "y_pred", "tmb_true", "tmb_pred"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{scenario} contains non-finite targets or predictions.")
        if not np.allclose(rows[["y_true", "tmb_true"]], reference[["y_true", "tmb_true"]]):
            raise ValueError(f"Observed TMB differs between {scenario} and RNA.")

    return aligned


# ==================================================================================
# PAIRED BOOTSTRAP BY PATIENT
# ==================================================================================
def scores(indices, patient_errors, sample_counts):
    # If a patient has several samples, all of its samples enter the draw together.
    error_means = patient_errors[indices].sum(axis=0) / sample_counts[indices].sum()
    error_means[:, [1, 3]] = np.sqrt(error_means[:, [1, 3]])
    return error_means


def bootstrap_comparisons(aligned):
    sample_counts = aligned["RNA"].groupby("patient_id").size().to_numpy()
    errors_by_scenario = []
    for scenario in SCENARIOS:
        rows = aligned[scenario]
        log_error = rows["y_pred"] - rows["y_true"]
        tmb_error = rows["tmb_pred"] - rows["tmb_true"]
        errors = pd.DataFrame({
            "mae_tmb": tmb_error.abs(),
            "rmse_tmb": tmb_error.pow(2),
            "mae_log": log_error.abs(),
            "rmse_log": log_error.pow(2),
        })
        patient_totals = errors.groupby(rows["patient_id"]).sum()
        errors_by_scenario.append(patient_totals[list(METRICS)].to_numpy())

    patient_errors = np.stack(errors_by_scenario, axis=1)
    n_patients = len(sample_counts)
    observed = scores(np.arange(n_patients), patient_errors, sample_counts)
    replicates = np.empty((N_BOOTSTRAP, len(SCENARIOS), len(METRICS)))
    rng = np.random.default_rng(SEED)

    for i in range(N_BOOTSTRAP):
        # The same patients are used for all scenarios within each replicate.
        indices = rng.integers(0, n_patients, size=n_patients)
        replicates[i] = scores(indices, patient_errors, sample_counts)

    tail = (1 - CONFIDENCE) / 2
    results = []
    for first, second in COMPARISONS:
        a, b = SCENARIOS.index(first), SCENARIOS.index(second)
        differences = replicates[:, a] - replicates[:, b]
        lower, upper = np.quantile(differences, [tail, 1 - tail], axis=0)
        for j, metric in enumerate(METRICS):
            results.append({
                "comparison": f"{first} vs {second}",
                "metric": metric,
                "score_first": observed[a, j],
                "score_second": observed[b, j],
                "difference": observed[a, j] - observed[b, j],
                "ci_95_lower": lower[j],
                "ci_95_upper": upper[j],
                "n_test_patients": n_patients,
                "n_test_samples": int(sample_counts.sum()),
                "n_bootstrap": N_BOOTSTRAP,
            })
    return pd.DataFrame(results)


# ==================================================================================
# RUN COMPARISONS AND SAVE RESULTS
# ==================================================================================
def main():
    results = bootstrap_comparisons(load_predictions())
    results.to_csv(OUTPUT_FILE, index=False)

    print("\n=== RANSAC paired bootstrap on the test set ===")
    print("A negative difference favors the first scenario.")
    print(results.round(4).to_string(index=False))
    print(f"\nResults saved in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
