
"""Evaluación conjunta de los seis modelos de regresión.

Modelos: Linear Regression, Polynomial, Huber, Theil-Sen,
RANSAC y Ridge.

Se comparan RNA, CNA y RNA+CNA.

El bootstrap es pareado y no estratificado.
Se mantienen 20.000 repeticiones y la semilla 42.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED = 42
N_BOOTSTRAP = 20000

FILES = {
    "LinearRegression": "linear_regression_results.csv",
    "Polynomial": "polynomial_regression_results.csv",
    "Huber": "huber_regression_results.csv",
    "TheilSen": "theilsen_regression_results.csv",
    "RANSAC": "ransac_regression_results.csv",
    "Ridge": "ridge_regression_results.csv",
}

PREDICTION_FILES = {
    "LinearRegression": "linear_regression_predictions.csv",
    "Polynomial": "polynomial_regression_predictions.csv",
    "Huber": "huber_regression_predictions.csv",
    "TheilSen": "theilsen_regression_predictions.csv",
    "RANSAC": "ransac_regression_predictions.csv",
    "Ridge": "ridge_regression_predictions.csv",
}


def main():
    # 1. COMPARISON OF ALL REGRESSION MODELS

    frames = []
    needed = {"scenario", "test_rmse", "test_mae", "test_r2"}

    for label, filename in FILES.items():
        path = RESULTS / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {filename}")

        df = pd.read_csv(path)

        if not needed.issubset(df.columns):
            raise ValueError(
                f"Missing columns in {filename}: "
                f"{needed - set(df.columns)}"
            )

        df["model"] = label
        frames.append(df)

    comparison = pd.concat(frames, ignore_index=True)

    expected_scenarios = {"RNA", "CNA", "RNA+CNA"}

    for model in FILES:
        model_df = comparison[comparison["model"] == model]

        if (
            len(model_df) != 3
            or set(model_df["scenario"]) != expected_scenarios
        ):
            raise ValueError(
                f"Incomplete scenarios for {model}"
            )

    # Baseline comparison
    baseline_path = RESULTS / "regression_baseline.csv"

    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        best_baseline = baseline["rmse"].min()

        comparison["beats_baseline_rmse"] = (
            comparison["test_rmse"] < best_baseline
        )

        print(f"Best baseline RMSE: {best_baseline:.4f}")

    cols = [
        "model",
        "scenario",
        "cv_rmse_mean",
        "cv_rmse_std",
        "test_rmse",
        "test_mae",
        "test_r2",
        "test_spearman",
        "beats_baseline_rmse",
    ]

    comparison = comparison[
        [c for c in cols if c in comparison.columns]
    ]

    comparison = comparison.sort_values("test_rmse")

    comparison.to_csv(
        RESULTS / "regression_comparison.csv",
        index=False
    )

    print("\n=== REGRESSION MODEL COMPARISON ===")
    print(comparison.round(4).to_string(index=False))
    print(f"\nTotal results: {len(comparison)}")

    # 2. PAIRED BOOTSTRAP FOR ALL SIX MODELS

    boot_rows = []

    for model, filename in PREDICTION_FILES.items():
        path = RESULTS / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {filename}")

        preds = pd.read_csv(path)

        required = {
            "scenario", "sample_id", "y_true", "y_pred"
        }

        if not required.issubset(preds.columns):
            raise ValueError(
                f"Missing columns in {filename}: "
                f"{required - set(preds.columns)}"
            )

        combined = preds[preds["scenario"] == "RNA+CNA"]

        for other in ["RNA", "CNA"]:
            simple = preds[preds["scenario"] == other]

            if combined.empty or simple.empty:
                raise ValueError(
                    f"Missing predictions: {model} - {other}"
                )

            # Align samples by sample_id
            a = combined[
                ["sample_id", "y_true", "y_pred"]
            ].merge(
                simple[["sample_id", "y_true", "y_pred"]],
                on="sample_id",
                suffixes=("_combined", "_simple"),
                validate="one_to_one"
            )

            if len(a) != len(combined) or len(a) != len(simple):
                raise ValueError(
                    f"Predictions not aligned: {model} {other}"
                )

            if not np.allclose(
                a["y_true_combined"],
                a["y_true_simple"]
            ):
                raise ValueError(
                    f"Different true values: {model} {other}"
                )

            # Original paired bootstrap methodology
            rng = np.random.default_rng(SEED)

            y = a["y_true_combined"].to_numpy()
            pc = a["y_pred_combined"].to_numpy()
            ps = a["y_pred_simple"].to_numpy()

            n = len(a)

            diffs_rmse = np.empty(N_BOOTSTRAP)
            diffs_mae = np.empty(N_BOOTSTRAP)

            for i in range(N_BOOTSTRAP):
                indices = rng.integers(0, n, size=n)

                e_c = y[indices] - pc[indices]
                e_s = y[indices] - ps[indices]

                diffs_rmse[i] = (
                    np.sqrt(np.mean(e_c ** 2))
                    - np.sqrt(np.mean(e_s ** 2))
                )

                diffs_mae[i] = (
                    np.mean(np.abs(e_c))
                    - np.mean(np.abs(e_s))
                )

            boot_rows.append({
                "model": model,
                "comparison": f"RNA+CNA vs {other}",
                "n_samples": n,
                "rmse_difference_mean": diffs_rmse.mean(),
                "rmse_ci_lower": np.percentile(
                    diffs_rmse, 2.5
                ),
                "rmse_ci_upper": np.percentile(
                    diffs_rmse, 97.5
                ),
                "mae_difference_mean": diffs_mae.mean(),
                "mae_ci_lower": np.percentile(
                    diffs_mae, 2.5
                ),
                "mae_ci_upper": np.percentile(
                    diffs_mae, 97.5
                ),
            })

    bootstrap = pd.DataFrame(boot_rows)

    if len(bootstrap) != 12:
        raise ValueError(
            f"Expected 12 bootstrap comparisons, "
            f"found {len(bootstrap)}"
        )

    bootstrap.to_csv(
        RESULTS / "regression_bootstrap_34.csv",
        index=False
    )

    print("\n=== PAIRED BOOTSTRAP RESULTS ===")
    print(bootstrap.round(4).to_string(index=False))
    print(f"\nTotal comparisons: {len(bootstrap)}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
