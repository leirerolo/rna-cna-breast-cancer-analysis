"""THEIL-SEN REGRESSION VISUALIZATIONS

Create paper-ready figures from the saved test predictions and results.
This script DOES NOT retrain the regression models.

Run from the project root:
    python regression/theilsen_regression_visualizations.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================================================
# PATHS AND SETTINGS
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "results" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = RESULTS / "theilsen_regression_predictions.csv"
RESULTS_FILE = RESULTS / "theilsen_regression_results.csv"
BASELINE_FILE = RESULTS / "regression_baseline.csv"

SCENARIOS = ["RNA", "CNA", "RNA+CNA"]
NAME = "theilsen_regression"

# ==================================================================================
# LOAD AND VALIDATE DATA
# ==================================================================================
for path in [PREDICTIONS_FILE, RESULTS_FILE]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the Theil-Sen model first.")

predictions = pd.read_csv(PREDICTIONS_FILE)
results = pd.read_csv(RESULTS_FILE)

required_predictions = {"scenario", "sample_id", "y_true", "y_pred"}
required_results = {"scenario", "test_rmse"}
if not required_predictions.issubset(predictions.columns):
    raise ValueError(f"Missing prediction columns: {sorted(required_predictions - set(predictions.columns))}")
if not required_results.issubset(results.columns):
    raise ValueError(f"Missing result columns: {sorted(required_results - set(results.columns))}")

for scenario in SCENARIOS:
    if predictions.loc[predictions["scenario"] == scenario].empty:
        raise ValueError(f"Missing test predictions for {scenario}")
    if results.loc[results["scenario"] == scenario].shape[0] != 1:
        raise ValueError(f"Expected exactly one results row for {scenario}")
    subset = predictions.loc[predictions["scenario"] == scenario]
    if subset["sample_id"].duplicated().any():
        raise ValueError(f"Duplicated sample_id in {scenario} predictions")
    if not np.isfinite(subset[["y_true", "y_pred"]].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or non-finite target/prediction in {scenario}")


def filename_scenario(scenario):
    """Use safe and consistent filenames for RNA+CNA."""
    return scenario.replace("+", "_")


# ==================================================================================
# 1. PREDICTED VS ACTUAL: THREE FIGURES
# ==================================================================================
for scenario in SCENARIOS:
    data = predictions.loc[predictions["scenario"] == scenario]
    actual = data["y_true"].to_numpy(dtype=float)
    predicted = data["y_pred"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.6, s=22)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], "--", label="Perfect prediction")
    ax.set_xlabel("Actual log1p(TMB)")
    ax.set_ylabel("Predicted log1p(TMB)")
    ax.set_title(f"Theil-Sen: predicted vs actual - {scenario}")
    ax.legend()
    fig.tight_layout()
    output = FIGURES / f"{NAME}_predicted_vs_actual_{filename_scenario(scenario)}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved: {output.relative_to(ROOT)}")


# ==================================================================================
# 2. RESIDUAL PLOTS: THREE FIGURES
# ==================================================================================
for scenario in SCENARIOS:
    data = predictions.loc[predictions["scenario"] == scenario]
    predicted = data["y_pred"].to_numpy(dtype=float)
    residuals = data["y_true"].to_numpy(dtype=float) - predicted

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(predicted, residuals, alpha=0.6, s=22)
    ax.axhline(0, linestyle="--", label="Zero residual")
    ax.set_xlabel("Predicted log1p(TMB)")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"Theil-Sen: residuals - {scenario}")
    ax.legend()
    fig.tight_layout()
    output = FIGURES / f"{NAME}_residuals_{filename_scenario(scenario)}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved: {output.relative_to(ROOT)}")


# ==================================================================================
# 3. TEST RMSE COMPARISON: ONE FIGURE
# ==================================================================================
ordered_results = results.set_index("scenario").loc[SCENARIOS]
fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(SCENARIOS, ordered_results["test_rmse"].to_numpy(dtype=float))

if BASELINE_FILE.is_file():
    baseline = pd.read_csv(BASELINE_FILE)
    if not baseline.empty and {"rmse", "baseline"}.issubset(baseline.columns):
        best_baseline = baseline.loc[baseline["rmse"].idxmin()]
        ax.axhline(float(best_baseline["rmse"]), linestyle="--",
                   label=f"Best baseline: {best_baseline['baseline']} (RMSE={best_baseline['rmse']:.4f})")
        ax.legend()
    else:
        print("Warning: baseline CSV has unexpected columns; baseline line omitted.")
else:
    print("Note: baseline CSV not found; RMSE figure will not show the baseline.")

for bar in bars:
    height = bar.get_height()
    ax.annotate(f"{height:.4f}", (bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom")
ax.set_ylim(0, max(ordered_results["test_rmse"].max(),
                   float(best_baseline["rmse"]) if "best_baseline" in locals() else 0) * 1.16)
ax.set_xlabel("Data scenario")
ax.set_ylabel("Test RMSE (lower is better)")
ax.set_title("Theil-Sen: test RMSE comparison")
fig.tight_layout()
output = FIGURES / f"{NAME}_rmse_comparison.png"
fig.savefig(output, dpi=300)
plt.close(fig)
print(f"Saved: {output.relative_to(ROOT)}")


# ==================================================================================
# 4. CHECK IF RNA AND RNA+CNA PREDICTIONS ARE IDENTICAL
# ==================================================================================
rna = predictions.loc[predictions["scenario"] == "RNA", ["sample_id", "y_true", "y_pred"]]
combined = predictions.loc[predictions["scenario"] == "RNA+CNA", ["sample_id", "y_true", "y_pred"]]
merged = rna.merge(combined, on="sample_id", suffixes=("_rna", "_combined"), validate="one_to_one")
if len(merged) != len(rna) or len(merged) != len(combined):
    raise ValueError("RNA and RNA+CNA must have exactly the same test sample IDs.")
if not np.allclose(merged["y_true_rna"], merged["y_true_combined"], rtol=0, atol=1e-10):
    raise ValueError("RNA and RNA+CNA have different true target values.")

max_difference = np.max(np.abs(merged["y_pred_rna"] - merged["y_pred_combined"]))
print("\n=== RNA vs RNA+CNA diagnostic ===")
print(f"Compared test samples: {len(merged)}")
print(f"Maximum absolute difference between predictions: {max_difference:.12g}")
if np.allclose(merged["y_pred_rna"], merged["y_pred_combined"], rtol=0, atol=1e-10):
    print("Predictions match to numerical precision. Check selected features to explain why.")
else:
    print("Predictions are different. Similar rounded metrics do not mean identical models.")

print(f"\nFinished. Seven figures saved in: {FIGURES}")
