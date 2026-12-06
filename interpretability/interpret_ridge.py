"""
INTERPRETABILITY (regression): best regression model = Ridge on RNA
(test RMSE 0.467, R2 0.352; lowest RMSE of the six regression models, also in CV).

Ridge is linear in the standardised expression z:  prediction = intercept + coef . z.
  - Model internals (intrinsic): the coefficients (effect on log1p(TMB) per SD of expression).
  - SHAP (post hoc, local): for a linear model the exact Shapley value of gene j is
    coef_j * (z_j - mean_j) (weight x centred value). Checked against shap.LinearExplainer.
Global importance = mean |SHAP| over the test patients. Background = training mean.
Because TMB differs between subtypes, the script also checks whether the model only
recognises the subtype (within-subtype correlation). Effects describe the MODEL, not causal biology.

Outputs: results/interpretability/ridge_RNA_genes.csv
         results/figures/interpretability/ridge_RNA_shap.png
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # no window: it only writes image files
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
import filters  # noqa: F401  (needed to load the saved pipeline)
from regression_data import load_regression_data, regression_metrics

P = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "results" / "interpretability"
FIGS = ROOT / "results" / "figures" / "interpretability"
for folder in (OUT, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS / "ridge_regression_RNA.joblib"   # saved by ridge_regression.py
N_TABLE = 30
N_PLOT = 15


def feature_names(pre, columns):
    """Gene names that survive the preprocessing steps (filters keep a mask_, scalers keep all)."""
    names = np.asarray(columns)
    for _, step in pre.steps:
        if step is None or isinstance(step, str):          # "passthrough"
            continue
        if hasattr(step, "mask_"):
            names = names[step.mask_]
        elif hasattr(step, "get_support"):
            names = names[step.get_support()]
        elif step.__class__.__name__ in ("StandardScaler", "RobustScaler", "MinMaxScaler",
                                         "FunctionTransformer"):   # same genes, only rescaled/cast
            continue
        else:
            raise ValueError(f"Cannot recover gene names through the step {step!r}")
    return names


# ==================================================================================
# DATA AND MODEL
# ==================================================================================
data = load_regression_data()
X, y, is_train = data["datasets"]["RNA"], data["y"], data["is_train"]
subtype = pd.read_csv(P / "clinical_945.csv", usecols=["SAMPLE_ID", "SUBTYPE"],
                      index_col="SAMPLE_ID")["SUBTYPE"].reindex(X.index)
X_train, X_test, y_test = X[is_train], X[~is_train], y[~is_train]

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"{MODEL_FILE} not found. Models in the folder: "
                            f"{sorted(f.name for f in MODELS.glob('*.joblib'))}")
model = joblib.load(MODEL_FILE)
pre, final = model[:-1], model[-1]
if not hasattr(final, "coef_"):
    raise ValueError("The last step of the pipeline has no coef_: it is not a linear model")

names = feature_names(pre, X.columns)
coef = np.ravel(final.coef_)
intercept = float(np.ravel(final.intercept_)[0])
Z_train = pre.transform(X_train).astype(np.float64)   # the pipeline casts to float32
Z_test = pre.transform(X_test).astype(np.float64)
assert Z_test.shape[1] == len(names) == len(coef)

pred = model.predict(X_test)
metrics = regression_metrics(y_test, pred)
print(f"Genes entering the model: {len(names)} | test patients: {len(Z_test)}")
print(f"Test RMSE {metrics['rmse']:.3f} | R2 {metrics['r2']:.3f} | Spearman {metrics['spearman']:.3f} "
      f"(reported: 0.467 / 0.352 / 0.638)")

# ==================================================================================
# SHAP (exact for a linear model)
# ==================================================================================
background = Z_train.mean(axis=0)
phi = coef * (Z_test - background)                    # test patients x genes
base_value = intercept + coef @ background
max_error = float(np.abs(base_value + phi.sum(axis=1) - pred).max())
assert max_error < 1e-3, \
    f"SHAP efficiency check failed (max error {max_error:.2g}): the model is not linear in the preprocessed genes"
print(f"Check: base value + sum of SHAP values reproduces the model predictions "
      f"(max absolute error {max_error:.1e}; the model predicts in float32)")

importance = np.abs(phi).mean(axis=0)
order = np.argsort(-importance)
cumulative = np.cumsum(importance[order]) / importance.sum()

def share(n):
    """Share of the total mean |SHAP| carried by the n most important genes."""
    return cumulative[min(n, len(cumulative)) - 1]


print(f"\nShare of the total mean |SHAP| carried by the top 10 / 20 / 100 genes: "
      f"{share(10):.1%} / {share(20):.1%} / {share(100):.1%}")
print(f"Genes needed to reach 50% / 80% of the total: "
      f"{int(np.searchsorted(cumulative, 0.5)) + 1} / {int(np.searchsorted(cumulative, 0.8)) + 1} "
      f"(out of {len(names)})")
print(f"Spearman between |coefficient| and mean |SHAP|: {spearmanr(np.abs(coef), importance)[0]:.3f}")

print(f"\nTop 15 genes (effect of +1 SD of expression on the predicted log1p(TMB)):")
for rank, g in enumerate(order[:min(15, len(names))], start=1):
    print(f"  {rank:2d}. {names[g]:<12s} coefficient {coef[g]:+.4f}  mean|SHAP| = {importance[g]:.4f}")

n_table = min(N_TABLE, len(names))
table = pd.DataFrame({
    "rank": np.arange(1, n_table + 1),
    "gene": names[order[:n_table]],
    "coefficient": coef[order[:n_table]],
    "mean_abs_shap": importance[order[:n_table]],
    "share_of_total": importance[order[:n_table]] / importance.sum(),
    "direction": np.where(coef[order[:n_table]] > 0, "higher expression -> higher predicted TMB",
                          "higher expression -> lower predicted TMB"),
})
table.to_csv(OUT / "ridge_RNA_genes.csv", index=False)

# ==================================================================================
# DOES THE MODEL ONLY RECOGNISE THE SUBTYPE?
# ==================================================================================
st = subtype[~is_train]
print("\nTest set, by subtype: n | mean actual log1p(TMB) | mean predicted | Spearman within the subtype")
for name in sorted(st.unique()):
    mask = (st == name).to_numpy()
    rho = spearmanr(y_test[mask], pred[mask])[0] if mask.sum() >= 10 else float("nan")
    print(f"  {name:<11s} {int(mask.sum()):4d} | {y_test[mask].mean():.3f} | {pred[mask].mean():.3f} | "
          f"{rho:+.3f}" + ("   (n < 10: not computed)" if mask.sum() < 10 else ""))

# ==================================================================================
# FIGURE: SHAP summary of the top genes + cumulative share of importance
# ==================================================================================
rng = np.random.default_rng(42)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})

n_plot = min(N_PLOT, len(names))
top = order[:n_plot]
for y_pos, g in enumerate(top[::-1]):
    ax1.scatter(phi[:, g], y_pos + rng.normal(0, 0.07, len(phi)), c=np.clip(Z_test[:, g], -2, 2),
                cmap="coolwarm", vmin=-2, vmax=2, s=10, alpha=0.8)
ax1.set_yticks(range(n_plot))
ax1.set_yticklabels(names[top[::-1]])
ax1.axvline(0, color="grey", lw=0.8)
ax1.set_xlabel("SHAP value (effect on the predicted log1p(TMB))")
ax1.set_title(f"Ridge on RNA: top {n_plot} genes, test patients")
fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-2, 2), cmap="coolwarm"), ax=ax1,
             label="Standardised expression (blue low, red high)")

n_curve = min(300, len(names))
ax2.plot(range(1, n_curve + 1), cumulative[:n_curve])
ax2.set_xlabel("Number of genes (ordered by importance)")
ax2.set_ylabel("Cumulative share of the total mean |SHAP|")
ax2.set_title("How concentrated is the explanation?")
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(FIGS / "ridge_RNA_shap.png", dpi=200)
plt.close(fig)

print(f"\nTable saved in {OUT}\nFigure saved in {FIGS}")