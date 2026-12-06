"""
DISCORDANCE (RNA vs CNA), SENSITIVITY (K-MEANS VS HIERARCHICAL) AND COX MODELS

- Aligns cluster labels between RNA and CNA using the Hungarian algorithm
- Discordant patient: aligned CNA cluster != RNA cluster
- Compares who is discordant under K-Means and under Hierarchical clustering

Cox proportional hazards models (discordant vs concordant):
- PRIMARY: OS, K-Means k = 2, adjusted for age and stage, stratified by PAM50
- SECONDARY: unadjusted, PFS, k = 3 and Hierarchical
  (no correction for multiple comparisons)
- Proportional hazards test for the primary model
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, confusion_matrix
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "results" / "clustering"
OUT.mkdir(parents=True, exist_ok=True)

KS = (2, 3)
METHODS = {"kmeans": "K-Means", "hier": "Hierarchical"}
FILE_NAMES = {"kmeans": "kmeans", "hier": "hierarchical"}
PRIMARY = ("kmeans", 2)   # method and k of the primary analysis


# ==================================================================================
# LABEL ALIGNMENT (HUNGARIAN ALGORITHM) AND DISCORDANCE
# ==================================================================================
#finds the permutation of CNA cluster IDs with maximum overlap with the RNA IDs,
#then flags the samples whose aligned CNA cluster differs from the RNA cluster
def find_discordant(labels_rna, labels_cna):
    cm = confusion_matrix(labels_rna, labels_cna)
    row_ind, col_ind = linear_sum_assignment(-cm)
    classes = np.unique(np.concatenate([labels_rna, labels_cna]))
    mapping = {classes[col]: classes[row] for row, col in zip(row_ind, col_ind)}

    aligned_cna = np.array([mapping[c] for c in labels_cna])
    return (labels_rna != aligned_cna).astype(int)


# ==================================================================================
# COX MODEL
# ==================================================================================
#adjusted = age (per 10 years) + stage (reference I), stratified by PAM50 subtype
def fit_cox_model(df, endpoint, exposure_col, adjusted):
    duration_col, event_col = f"{endpoint}_MONTHS", f"{endpoint}_EVENT"
    cols = [duration_col, event_col, exposure_col]
    if adjusted:
        cols += ["AGE_10Y", "STAGE_GROUP", "SUBTYPE"]

    sub = df[cols].dropna().copy()
    sub = sub[sub[duration_col] > 0]   # times <= 0 are excluded

    if adjusted:
        sub["STAGE_GROUP"] = pd.Categorical(sub["STAGE_GROUP"], categories=["I", "II", "III-IV"])
        sub = pd.get_dummies(sub, columns=["STAGE_GROUP"], drop_first=True, dtype=float)

    cph = CoxPHFitter()
    cph.fit(sub, duration_col=duration_col, event_col=event_col,
            strata=["SUBTYPE"] if adjusted else None)

    summary = cph.summary.loc[exposure_col]
    result = {
        "endpoint": endpoint,
        "adjusted": adjusted,
        "n_patients": len(sub),
        "n_events": int(sub[event_col].sum()),
        "HR": float(np.exp(summary["coef"])),
        "HR_ci_lower": float(np.exp(summary["coef lower 95%"])),
        "HR_ci_upper": float(np.exp(summary["coef upper 95%"])),
        "p_value": float(summary["p"]),
    }
    return result, cph, sub


# ==================================================================================
# DATA
# ==================================================================================
t_start = time.time()
clin = pd.read_csv(PROCESSED / "clinical_covariates.csv", index_col="SAMPLE_ID")
sample_ids = clin.index

labels = {}
for method, file_name in FILE_NAMES.items():
    for modality in ("RNA", "CNA"):
        path = OUT / f"labels_{file_name}_{modality}.csv"
        labels[method, modality] = pd.read_csv(path, index_col="sample_id").loc[sample_ids]

# ==================================================================================
# DISCORDANCE AND SENSITIVITY: K-MEANS VS HIERARCHICAL
# ==================================================================================
discordance = pd.DataFrame(index=sample_ids)
sensitivity_rows = []

for k in KS:
    for method in METHODS:
        discordance[f"{method}_disc_k{k}"] = find_discordant(
            labels[method, "RNA"][f"k{k}"].to_numpy(),
            labels[method, "CNA"][f"k{k}"].to_numpy(),
        )

    km = discordance[f"kmeans_disc_k{k}"]
    hc = discordance[f"hier_disc_k{k}"]
    row = {
        "k": k,
        "kmeans_discordant_n": int(km.sum()),
        "kmeans_discordant_pct": float(km.mean() * 100),
        "hier_discordant_n": int(hc.sum()),
        "hier_discordant_pct": float(hc.mean() * 100),
        "discordance_classification_overlap_pct": float((km == hc).mean() * 100),
        "discordance_ari_km_vs_hier": float(adjusted_rand_score(km, hc)),
        "discordance_ami_km_vs_hier": float(adjusted_mutual_info_score(km, hc)),
    }
    sensitivity_rows.append(row)

    print(f"\n{'=' * 80}\nSensitivity K-Means vs Hierarchical (k = {k})")
    print(f"K-Means discordant:      {km.sum()} / {len(km)} ({km.mean():.1%})")
    print(f"Hierarchical discordant: {hc.sum()} / {len(hc)} ({hc.mean():.1%})")
    print(f"Agreement on who is discordant: {row['discordance_classification_overlap_pct']:.1f}% | "
          f"ARI = {row['discordance_ari_km_vs_hier']:.3f} | "
          f"AMI = {row['discordance_ami_km_vs_hier']:.3f}")
    print(pd.crosstab(km, hc))

discordance.assign(SUBTYPE=clin["SUBTYPE"]).rename_axis("SAMPLE_ID").to_csv(
    OUT / "sensitivity_discordance_labels.csv")
pd.DataFrame(sensitivity_rows).to_csv(OUT / "sensitivity_kmeans_vs_hierarchical.csv", index=False)

# ==================================================================================
# COX MODELS
# ==================================================================================
cox_df = clin.join(discordance)
cox_rows, primary_fit = [], None

for method, method_name in METHODS.items():
    for k in KS:
        #unadjusted OS | adjusted OS | adjusted PFS
        for endpoint, adjusted in (("OS", False), ("OS", True), ("PFS", True)):
            result, cph, sub = fit_cox_model(cox_df, endpoint, f"{method}_disc_k{k}", adjusted)
            is_primary = (method, k) == PRIMARY and endpoint == "OS" and adjusted
            if is_primary:
                primary_fit = (cph, sub)
            cox_rows.append({
                "analysis": "primary" if is_primary else "secondary",
                "method": method_name,
                "k": k,
                **result,
            })

cox_summary = pd.DataFrame(cox_rows).sort_values("analysis", kind="stable")  # primary first
cox_summary.to_csv(OUT / "cox_discordance_sensitivity_results.csv", index=False)

print(f"\n{'=' * 80}\nCOX PROPORTIONAL HAZARDS SUMMARY (HR: discordant vs concordant)")
print(cox_summary.to_string(index=False))

# ==================================================================================
# PROPORTIONAL HAZARDS ASSUMPTION (PRIMARY MODEL)
# ==================================================================================
ph_test = proportional_hazard_test(*primary_fit, time_transform="rank")
ph_test.summary.to_csv(OUT / "cox_primary_ph_test.csv")

print(f"\n{'=' * 80}\nProportional hazards test, primary model (small p = possible violation)")
print(ph_test.summary.to_string())

print(f"\nDone in {time.time() - t_start:.0f}s\nResults saved in: {OUT}")