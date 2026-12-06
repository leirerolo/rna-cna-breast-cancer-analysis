"""
INTERPRETABILITY (classification): 
Done in the best classifier -> linear SVM on RNA (test macro-F1 0.914, CV macro-F1 0.875)

- multiclass linear SVM: set of 6 pairwise (one-vs-one) linear classifiers
- for each subtype c: we build its "class score" = the sum of the pairwise margins
  in which c takes part (+ when c is the first class of the pair, - otherwise)

Score is linear in the standardised expression z: S_c(x) = V_c . z + constant
- model internals (intrinsic interpretability): the weights V_c
- SHAP: for a linear model the exact Shapley value of gene j is
    V_cj * (z_j - mean_j), the case described in the SHAP theory (weight x centred value)
    It was checked against shap.LinearExplainer with the same background

Global importance = mean |SHAP| over the test patients
Background (mean_j) = training mean
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
import filters

P = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "results" / "interpretability"
FIGS = ROOT / "results" / "figures" / "interpretability"
for folder in (OUT, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS / "svm_RNA.joblib"
#for each subtype, we are showing in the csv the 25 most relevant genes, 
#and the 12 most relevant in the SHAP plot; selected according to mean_abs_shap
N_TABLE = 25
N_PLOT = 12

PAM50 = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDCA1", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7",
    "KIF2C", "KNTC2", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "ORC6L",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B",
    "TYMS", "UBE2C", "UBE2T"
}


def feature_names(pre, columns):
    #gene names that survive the preprocessing steps (filters keep a mask_, scalers keep all)
    names = np.asarray(columns)
    for _, step in pre.steps:
        if hasattr(step, "mask_"):
            names = names[step.mask_]
        elif hasattr(step, "get_support"):
            names = names[step.get_support()]
        elif step.__class__.__name__ in ("StandardScaler", "RobustScaler", "MinMaxScaler"):
            continue
        else:
            raise ValueError(f"Cannot recover gene names through the step {step!r}")
    return names


# ==================================================================================
# DATA AND MODEL
# ==================================================================================
clinical = pd.read_csv(P / "clinical_945.csv", usecols=["SAMPLE_ID", "PATIENT_ID", "SUBTYPE"],
                       index_col="SAMPLE_ID")
split = pd.read_csv(P / "patient_split.csv").set_index("PATIENT_ID")["split"]
rna = pd.read_parquet(P / "rna_log2.parquet")
assert rna.index.equals(clinical.index), "RNA samples differ from the clinical table"

is_train = clinical["PATIENT_ID"].map(split).eq("train").to_numpy()
X_train, X_test = rna[is_train], rna[~is_train]
y_test = clinical["SUBTYPE"][~is_train]

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"{MODEL_FILE} not found. Models in the folder: "
                            f"{sorted(f.name for f in MODELS.glob('*.joblib'))}")
model = joblib.load(MODEL_FILE)
pre, svm = model[:-1], model[-1]
assert svm.kernel == "linear", "Only a linear kernel can be read from the weights"

names = feature_names(pre, rna.columns)
Z_train, Z_test = pre.transform(X_train), pre.transform(X_test)
assert Z_test.shape[1] == len(names) == svm.coef_.shape[1]
print(f"Genes entering the SVM: {len(names)} | test patients: {len(Z_test)}")
print(f"Test macro-F1 of the loaded model: "
      f"{f1_score(y_test, model.predict(X_test), average='macro'):.3f}  (reported: 0.914)")


# ==================================================================================
# CLASS SCORES FROM THE PAIRWISE CLASSIFIERS
# ==================================================================================
classes = svm.classes_
k = len(classes)
pairs = [(i, j) for i in range(k) for j in range(i + 1, k)] #same order as coef_ rows
V = np.zeros((k, len(names)))
for row, (i, j) in enumerate(pairs):
    V[i] += svm.coef_[row] #a positive pairwise decision favours the first class
    V[j] -= svm.coef_[row]

#we check if the pairwise votes reproduce svm.predict exactly
decision = Z_test @ svm.coef_.T + svm.intercept_
votes = np.zeros((len(Z_test), k))
for row, (i, j) in enumerate(pairs):
    first = decision[:, row] > 0
    votes[first, i] += 1
    votes[~first, j] += 1

agreement = float((classes[votes.argmax(1)] == svm.predict(Z_test)).mean())
print(f"Check: pairwise votes reproduce svm.predict in {agreement:.1%} of test patients")
if agreement < 0.99:
    print("   WARNING: the reconstruction of the pairwise classifiers does not match the model")


# ==================================================================================
# SHAP (exact for a linear model) AND TABLES
# ==================================================================================
background = Z_train.mean(axis=0)
rows, shap_values = [], {}
for c, cls in enumerate(classes):
    phi = (Z_test - background) * V[c] #test patients x genes
    shap_values[cls] = phi
    importance = np.abs(phi).mean(axis=0)
    rho = spearmanr(np.abs(V[c]), importance)[0]
    order = np.argsort(-importance)

    print(f"\n=== {cls.replace('BRCA_', '')} === (Spearman between |weight| and mean |SHAP|: {rho:.3f})")
    top = order[:N_TABLE]
    n_pam50 = sum(names[g] in PAM50 for g in top)
    print(f"Top {N_TABLE} genes that are PAM50 genes: {n_pam50}")
    
    for rank, g in enumerate(top, start=1):
        rows.append({
            "subtype": cls, "rank": rank, "gene": names[g],
            "direction": "higher expression -> higher score" if V[c, g] > 0
                         else "higher expression -> lower score",
            "weight": V[c, g], "mean_abs_shap": importance[g],
            "in_pam50_list": names[g] in PAM50,
        })
    for rank, g in enumerate(order[:10], start=1):
        arrow = "up  " if V[c, g] > 0 else "down"
        print(f"  {rank:2d}. {names[g]:<12s} {arrow}  mean|SHAP| = {importance[g]:.4f}"
              f"{'  [PAM50]' if names[g] in PAM50 else ''}")

pd.DataFrame(rows).to_csv(OUT / "svm_RNA_genes_by_subtype.csv", index=False)

# ==================================================================================
# FIGURE: SHAP summary (importance + effect) per subtype
# ==================================================================================
rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, (c, cls) in zip(axes.ravel(), enumerate(classes)):
    phi = shap_values[cls]
    order = np.argsort(-np.abs(phi).mean(axis=0))[:N_PLOT]
    for y_pos, g in enumerate(order[::-1]):
        ax.scatter(phi[:, g], y_pos + rng.normal(0, 0.07, len(phi)), c=np.clip(Z_test[:, g], -2, 2),
                   cmap="coolwarm", vmin=-2, vmax=2, s=10, alpha=0.8)
    ax.set_yticks(range(N_PLOT))
    ax.set_yticklabels([names[g] + (" *" if names[g] in PAM50 else "") for g in order[::-1]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(f"{cls.replace('BRCA_', '')}: top {N_PLOT} genes")
    ax.set_xlabel("SHAP value (effect on the subtype score)")

fig.suptitle("Linear SVM on RNA: SHAP of the test patients (colour = expression: blue low, red high; "
             "* = PAM50 gene, list from memory)")
fig.tight_layout(rect=(0, 0, 0.93, 0.96))
colorbar_ax = fig.add_axes([0.94, 0.3, 0.015, 0.4])
fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-2, 2), cmap="coolwarm"), cax=colorbar_ax,
             label="Standardised expression")
fig.savefig(FIGS / "svm_RNA_shap_summary.png", dpi=200)
plt.close(fig)

print(f"\nTable saved in {OUT}\nFigure saved in {FIGS}")