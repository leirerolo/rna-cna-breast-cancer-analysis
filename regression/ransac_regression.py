"""RANSAC regression for log1p(TMB_NONSYNONYMOUS).

Use PCA to keep random subsets small. Tune the number of components and
RANSAC's residual threshold with patient-grouped training folds.
"""

from pathlib import Path
import sys
import time

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.stats import median_abs_deviation
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

# Import filters.py and regression_data.py from the Preprocessing folder.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
from filters import ModalFrequencyFilter, ZeroFractionFilter
from regression_data import load_regression_data, regression_metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==================================================================================
# PATHS AND SETTINGS
# ==================================================================================
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

SEED = 42
N_FOLDS = 5
N_TRIALS = 30
K_MAX = 8  # Small subsets make it easier to find a consensus in 300 draws.
CNA_KIND = "disc"

# ==================================================================================
# DATA
# ==================================================================================
data = load_regression_data(cna_kind=CNA_KIND)

datasets = data["datasets"]
y = data["y"]
is_train = data["is_train"]
patient_ids = data["patient_ids"]

y_train, y_test = y[is_train], y[~is_train]
groups_train = patient_ids[is_train].to_numpy()
groups_test = patient_ids[~is_train].to_numpy()

print(f"Samples with TMB -> train: {is_train.sum()} | test: {(~is_train).sum()}", flush=True)
print(f"Patients -> train: {len(np.unique(groups_train))} | test: {len(np.unique(groups_test))}", flush=True)
assert set(groups_train).isdisjoint(set(groups_test)), "A patient appears in both train and test!"

# ==================================================================================
# SEARCH SPACE
# ==================================================================================
def suggest_ransac(trial, k_max):
    return dict(
        k=trial.suggest_int("k", 3, k_max),
        mad_multiplier=trial.suggest_float("mad_multiplier", 1.0, 3.0),
    )


def make_ransac(params, y_train):
    k = params["k"]
    threshold = params["mad_multiplier"] * median_abs_deviation(y_train)
    if threshold <= 0:
        raise ValueError("The training target has zero median absolute deviation.")
    components = ColumnTransformer([("keep", "passthrough", slice(0, k))])
    model = RANSACRegressor(
        estimator=LinearRegression(),
        min_samples=k + 1,
        residual_threshold=threshold,
        max_trials=300,
        random_state=SEED,
    )
    return Pipeline([("components", components), ("ransac", model)])


# ==================================================================================
# COMBINATIONS
# ==================================================================================
def cna_filter():
    if CNA_KIND == "disc":
        return ModalFrequencyFilter(threshold=0.95)
    return "passthrough"


def tail():
    return [
        ("scale", StandardScaler()),
        # Keep the preprocessed folds in single precision to limit memory use.
        ("float32", FunctionTransformer(np.float32)),
        ("pca", PCA(n_components=K_MAX, svd_solver="randomized", random_state=SEED)),
    ]


rna_cna = datasets["RNA+CNA"]
rna_columns = [column for column in rna_cna if column.startswith("RNA_")]
cna_columns = [column for column in rna_cna if column.startswith("CNA_")]

combinations = {
    "RNA": (
        datasets["RNA"],
        Pipeline([("filter", ZeroFractionFilter(threshold=0.95))] + tail()),
    ),
    "CNA": (
        datasets["CNA"],
        Pipeline([("filter", cna_filter())] + tail()),
    ),
    "RNA+CNA": (
        rna_cna,
        Pipeline([
            ("filter", ColumnTransformer([
                ("rna", ZeroFractionFilter(threshold=0.95), rna_columns),
                ("cna", cna_filter(), cna_columns),
            ])),
        ] + tail()),
    ),
}

# ==================================================================================
# OPTUNA TUNING (cross-validation on train samples only)
# ==================================================================================
cv = GroupKFold(n_splits=N_FOLDS)
initial_trials = [dict(k=k, mad_multiplier=3.0) for k in (3, 5, 8)]


def tune(pipe, x_train, y_train, groups_train):
    # Each train-only preprocessing fit is reused across Optuna trials.
    folds = []
    for train_idx, val_idx in cv.split(x_train, y_train, groups_train):
        fit_pipe = clone(pipe)
        y_fit = y_train.iloc[train_idx]
        x_fit = fit_pipe.fit_transform(x_train.iloc[train_idx], y_fit)
        x_val = fit_pipe.transform(x_train.iloc[val_idx])
        folds.append((x_fit, y_fit, x_val, y_train.iloc[val_idx]))

    k_max = min(K_MAX, *(min(len(x_fit) - 1, x_fit.shape[1]) for x_fit, _, _, _ in folds))
    if k_max < 5:
        raise ValueError(f"Insufficient training samples or surviving features (k_max={k_max}).")

    def objective(trial):
        params = suggest_ransac(trial, k_max)
        rmses, r2_scores = [], []
        for x_fit, y_fit, x_val, y_val in folds:
            model = make_ransac(params, y_fit).fit(x_fit, y_fit)
            prediction = model.predict(x_val)
            rmses.append(float(np.sqrt(mean_squared_error(y_val, prediction))))
            r2_scores.append(float(r2_score(y_val, prediction)))
        trial.set_user_attr("fold_rmse", rmses)
        trial.set_user_attr("fold_r2", r2_scores)
        return float(np.mean(rmses))

    started = time.monotonic()

    def log_trial(study, trial):
        print(
            f"  trial {trial.number + 1}/{N_TRIALS} | RMSE={trial.value:.3f} "
            f"| {trial.params} | {time.monotonic() - started:.0f}s",
            flush=True,
        )

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    for params in initial_trials:
        study.enqueue_trial(params)
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[log_trial])

    # Refit the complete pipeline on the full training partition.
    estimator = make_ransac(study.best_params, y_train)
    model = Pipeline(pipe.steps + estimator.steps).fit(x_train, y_train)
    return model, study


# ==================================================================================
# TRAINING AND FINAL EVALUATION (test, once)
# ==================================================================================
def train_and_evaluate():
    tmb_test = data["tmb_raw"][~is_train].to_numpy()
    # Estimate both reference constants using the training partition.
    baseline_log = y_train.mean()
    baseline_rmse = regression_metrics(y_test, np.full(len(y_test), baseline_log))["rmse"]
    baseline_tmb = data["tmb_raw"][is_train].median()
    baseline_mae_tmb = float(np.abs(tmb_test - baseline_tmb).mean())
    rows, fold_rows, pred_rows = [], [], []

    for scenario, (x, pipe) in combinations.items():
        print(f"\n=== {scenario} ===", flush=True)
        x_train, x_test = x[is_train], x[~is_train]
        model, study = tune(pipe, x_train, y_train, groups_train)
        study.trials_dataframe().to_csv(RESULTS / f"ransac_regression_trials_{scenario}.csv", index=False)
        joblib.dump(model, MODELS / f"ransac_regression_{scenario.replace('+', '_')}.joblib")

        attrs = study.best_trial.user_attrs
        fold_rmse, fold_r2 = attrs["fold_rmse"], attrs["fold_r2"]
        for fold, (rmse, r2) in enumerate(zip(fold_rmse, fold_r2)):
            fold_rows.append(dict(scenario=scenario, model="RANSAC", fold=fold, rmse=rmse, r2=r2))

        train_metrics = regression_metrics(y_train, model.predict(x_train))
        pred_test = model.predict(x_test)
        test_metrics = regression_metrics(y_test, pred_test)
        pred_tmb = np.maximum(0, np.expm1(pred_test))
        tmb_metrics = regression_metrics(tmb_test, pred_tmb)
        pred_rows.append(pd.DataFrame({
            "scenario": scenario,
            "sample_id": x_test.index,
            "patient_id": groups_test,
            "y_true": y_test.to_numpy(),
            "y_pred": pred_test,
            "tmb_true": tmb_test,
            "tmb_pred": pred_tmb,
        }))

        row = {
            "scenario": scenario,
            "model": "RANSAC",
            "n_trials": N_TRIALS,
            "cna_kind": CNA_KIND,
            "best_params": str(study.best_params),
            "cv_rmse_mean": float(np.mean(fold_rmse)),
            "cv_rmse_std": float(np.std(fold_rmse)),
            "cv_r2_mean": float(np.mean(fold_r2)),
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            **{f"test_{metric}": value for metric, value in test_metrics.items()},
            **{f"test_{metric}_tmb": value for metric, value in tmb_metrics.items()},
            "baseline_rmse": baseline_rmse,
            "beats_baseline_rmse": test_metrics["rmse"] < baseline_rmse,
            "rmse_improvement": baseline_rmse - test_metrics["rmse"],
            "rmse_improvement_pct": (1 - test_metrics["rmse"] / baseline_rmse) * 100,
            "baseline_mae_tmb": baseline_mae_tmb,
            "mae_tmb_improvement_pct": (1 - tmb_metrics["mae"] / baseline_mae_tmb) * 100,
        }
        rows.append(row)
        print(f"Best params: {study.best_params}")
        print(f"CV RMSE: {row['cv_rmse_mean']:.3f} +/- {row['cv_rmse_std']:.3f} | CV R2: {row['cv_r2_mean']:.3f}")
        print(f"TEST RMSE (log1p): {row['test_rmse']:.3f} | MAE (TMB): {row['test_mae_tmb']:.3f}", flush=True)

        # Save finished scenarios so an interruption preserves completed work.
        pd.DataFrame(rows).to_csv(RESULTS / "ransac_regression_results.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(RESULTS / "ransac_regression_cv_folds.csv", index=False)
        pd.concat(pred_rows, ignore_index=True).to_csv(RESULTS / "ransac_regression_predictions.csv", index=False)


    # ==================================================================================
    # COMPARISON WITH CONSTANT BASELINE
    # ==================================================================================
    print(f"\nConstant baseline (log1p RMSE): {baseline_rmse:.3f}")
    print(pd.DataFrame(rows)[
        ["scenario", "test_rmse", "test_mae", "test_r2", "rmse_improvement_pct"]
    ].round(3).to_string(index=False))
    print(f"\nStored in {RESULTS} and {MODELS}")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        train_and_evaluate()
