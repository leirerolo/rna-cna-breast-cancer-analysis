"""Visualize RANSAC test predictions and TMB ranges for each input scenario."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


# ==================================================================================
# PATHS AND SETTINGS
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS_FILE = RESULTS / "ransac_regression_predictions.csv"

SCENARIOS = ("RNA", "CNA", "RNA+CNA")
RANGE_LABELS = ("Low", "Medium", "High")
SCENARIO_COLORS = ("#1B7087", "#725392", "#257D66")
TARGET = "TMB_NONSYNONYMOUS"
METRIC_COLUMNS = ["y_true", "y_pred", "tmb_true", "tmb_pred"]
REFERENCE_COLOR = "#51606F"


# ==================================================================================
# LOAD TEST PREDICTIONS AND DEFINE TMB RANGES FROM TRAINING
# ==================================================================================
def load_data():
    clinical = pd.read_csv(
        PROCESSED / "clinical_945.csv",
        usecols=["SAMPLE_ID", "PATIENT_ID", TARGET],
    ).dropna(subset=[TARGET]).set_index("SAMPLE_ID", verify_integrity=True).sort_index()
    split = pd.read_csv(
        PROCESSED / "patient_split.csv",
        usecols=["PATIENT_ID", "split"],
    ).set_index("PATIENT_ID", verify_integrity=True)["split"]
    partitions = clinical["PATIENT_ID"].map(split)
    if not partitions.isin(["train", "test"]).all():
        raise ValueError("A patient with TMB is missing a train/test assignment.")

    training_tmb = clinical.loc[partitions.eq("train"), TARGET].to_numpy(dtype=float)
    if not training_tmb.size or not np.isfinite(training_tmb).all() or (training_tmb < 0).any():
        raise ValueError("The training partition needs finite, non-negative TMB values.")
    thresholds = np.quantile(training_tmb, [1 / 3, 2 / 3])
    if thresholds[0] >= thresholds[1]:
        raise ValueError("The training TMB terciles must define three distinct ranges.")

    reference = clinical.loc[partitions.eq("test")]
    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        usecols=["scenario", "sample_id", "patient_id", *METRIC_COLUMNS],
    )
    by_scenario = {}
    for scenario in SCENARIOS:
        data = predictions.loc[predictions["scenario"].eq(scenario)]
        data = data.set_index("sample_id", verify_integrity=True).sort_index()
        if data.empty or not data.index.equals(reference.index):
            raise ValueError(f"{scenario} does not cover the expected test samples.")
        if not np.array_equal(data["patient_id"], reference["PATIENT_ID"]):
            raise ValueError(f"Patient IDs differ from the test split for {scenario}.")
        if not np.isfinite(data[METRIC_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError(f"{scenario} contains non-finite targets or predictions.")
        if not np.allclose(data["tmb_true"], reference[TARGET]):
            raise ValueError(f"Observed TMB differs from the clinical data for {scenario}.")
        if (data["tmb_pred"] < 0).any():
            raise ValueError(f"{scenario} contains negative predictions on the original TMB scale.")
        by_scenario[scenario] = data
    return by_scenario, thresholds


# ==================================================================================
# CONFUSION MATRICES FOR TMB RANGES
# ==================================================================================
def plot_confusion_matrices(by_scenario, thresholds):
    lower, upper = thresholds
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.65))
    fig.subplots_adjust(left=0.09, right=0.89, bottom=0.19, top=0.77, wspace=0.27)
    fig.suptitle("RANSAC  |  TMB ranges on the test set", y=0.96, fontsize=17, fontweight="bold")
    fig.text(
        0.5, 0.853,
        f"Training tertiles (mut/Mb)   ·   Low ≤ {lower:.2f}   ·   "
        f"Medium ({lower:.2f}, {upper:.2f}]   ·   High > {upper:.2f}",
        ha="center", color=REFERENCE_COLOR, fontsize=10,
    )

    for ax, scenario in zip(axes, SCENARIOS):
        data = by_scenario[scenario]
        actual = np.digitize(data["tmb_true"], thresholds, right=True)
        predicted = np.digitize(data["tmb_pred"], thresholds, right=True)
        counts = confusion_matrix(actual, predicted, labels=[0, 1, 2])
        row_totals = counts.sum(axis=1, keepdims=True)
        fractions = np.divide(
            counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals > 0
        )
        heatmap = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ax.set_title(scenario, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(range(3), labels=RANGE_LABELS)
        ax.set_yticks(range(3), labels=RANGE_LABELS)
        ax.set_xlabel("Predicted range")
        ax.tick_params(length=0, pad=5)
        for row, col in np.ndindex(counts.shape):
            annotation = f"{fractions[row, col]:.0%}\n(n={counts[row, col]})"
            ax.text(
                col, row, annotation, ha="center", va="center", fontsize=10,
                color="white" if fractions[row, col] > 0.56 else "#193047",
            )
        for spine in ax.spines.values():
            spine.set_color("#CCD5DE")
    axes[0].set_ylabel("Observed range")
    colorbar_ax = fig.add_axes([0.913, 0.21, 0.013, 0.53])
    colorbar = fig.colorbar(heatmap, cax=colorbar_ax, format=PercentFormatter(1))
    colorbar.set_label("Share within observed range")
    colorbar.outline.set_edgecolor("#CCD5DE")

    output = FIGURES / "ransac_regression_confusion_matrices.png"
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    return output


# ==================================================================================
# OBSERVED VS PREDICTED AND RESIDUAL PLOTS
# ==================================================================================
def plot_regression_diagnostics(by_scenario):
    prediction_values = np.concatenate([
        data[["y_true", "y_pred"]].to_numpy().ravel() for data in by_scenario.values()
    ])
    scale_min = min(0, float(prediction_values.min()))
    scale_max = max(0, float(prediction_values.max()))
    scale_pad = max(0.05, 0.035 * (scale_max - scale_min))
    prediction_limits = (scale_min - scale_pad, scale_max + scale_pad)
    residual_range = 1.06 * max(
        0.1, max((data["y_true"] - data["y_pred"]).abs().max() for data in by_scenario.values())
    )
    n = len(by_scenario["RNA"])
    fig, axes = plt.subplots(
        2, 3, figsize=(12.2, 8.0), sharex="row", sharey="row", layout="constrained"
    )
    fig.suptitle(
        f"RANSAC  |  TMB prediction diagnostics   ·   {n} test samples",
        fontsize=17, fontweight="bold",
    )

    for col, (scenario, color) in enumerate(zip(SCENARIOS, SCENARIO_COLORS)):
        data = by_scenario[scenario]
        observed, predicted = data["y_true"], data["y_pred"]
        residual = observed - predicted
        mae = (data["tmb_true"] - data["tmb_pred"]).abs().mean()

        prediction_ax = axes[0, col]
        prediction_ax.plot(
            prediction_limits, prediction_limits,
            linestyle="--", linewidth=1.05, color=REFERENCE_COLOR,
        )
        prediction_ax.scatter(observed, predicted, s=22, alpha=0.57, color=color, edgecolors="none")
        prediction_ax.set(
            title=f"{scenario}   ·   MAE {mae:.2f} mut/Mb",
            xlabel="Observed log1p(TMB)",
            xlim=prediction_limits,
            ylim=prediction_limits,
            aspect="equal",
        )

        residual_ax = axes[1, col]
        residual_ax.axhline(0, linestyle="--", linewidth=1.05, color=REFERENCE_COLOR)
        residual_ax.scatter(predicted, residual, s=22, alpha=0.57, color=color, edgecolors="none")
        residual_ax.set(xlabel="Predicted log1p(TMB)", ylim=(-residual_range, residual_range))

    axes[0, 0].set_ylabel("Predicted log1p(TMB)")
    axes[1, 0].set_ylabel("Residual (observed − predicted)")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#E6EDF3", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#BDCAD6")
        ax.tick_params(color="#BDCAD6", labelcolor="#26364A")

    output = FIGURES / "ransac_regression_diagnostics.png"
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    return output


# ==================================================================================
# GENERATE FIGURES FROM SAVED PREDICTIONS
# ==================================================================================
def main():
    by_scenario, thresholds = load_data()
    FIGURES.mkdir(parents=True, exist_ok=True)
    print(f"Training TMB range thresholds: {thresholds[0]:.4f}, {thresholds[1]:.4f} mut/Mb")
    for path in (plot_confusion_matrices(by_scenario, thresholds), plot_regression_diagnostics(by_scenario)):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
