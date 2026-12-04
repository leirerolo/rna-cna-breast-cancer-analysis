"""
CLUSTERING EXTRA: 
are discordant tumours molecularly / clinically distinct?

we compare discordant and concordant tumours on variables
that were NOT used to build the clusters:
  categorical: PAM50 subtype, stage group      -> chi-square test
  numeric:     age, log1p(TMB), aneuploidy score -> Mann-Whitney U test
The five p-values are corrected with the Holm procedure

LIMITATION: the aneuploidy score appears to be derived from copy-number data, so an
association with the CNA clustering is expected by construction
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "results" / "clustering"

PRIMARY = "discordant_spectral_k2"

groups = pd.read_csv(OUT / "discordance_groups.csv", index_col="sample_id")[PRIMARY]
covariates = pd.read_csv(P / "clinical_covariates.csv", index_col="SAMPLE_ID")
clinical = pd.read_csv(P / "clinical_945.csv", index_col="SAMPLE_ID",
                       usecols=["SAMPLE_ID", "TMB_NONSYNONYMOUS", "ANEUPLOIDY_SCORE"])

frame = covariates.join(clinical).join(groups.rename("group"), how="inner")
frame["LOG1P_TMB"] = np.log1p(frame["TMB_NONSYNONYMOUS"])
frame["group_name"] = frame["group"].map({0: "concordant", 1: "discordant"})
print(f"Patients: {len(frame)} | concordant: {int((frame['group'] == 0).sum())} | "
      f"discordant: {int((frame['group'] == 1).sum())}")


def holm(p_values):
    #Holm step-down adjusted p-values
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


rows = []

for variable in ("SUBTYPE", "STAGE_GROUP"):
    data = frame.dropna(subset=[variable])
    table = pd.crosstab(data[variable], data["group_name"])
    chi2, p, _, expected = chi2_contingency(table)
    print(f"\n{variable} (chi-square p = {p:.4f}; smallest expected count = {expected.min():.1f})")
    print(table.join(table.div(table.sum(axis=0), axis=1).round(3), rsuffix=" (fraction)").to_string())
    rows.append({"variable": variable, "test": "chi-square", "n": len(data), "p": p,
                 "summary": "; ".join(f"{level}: {table.loc[level, 'concordant']}/{table.loc[level, 'discordant']}"
                                      for level in table.index)})

for variable in ("AGE", "LOG1P_TMB", "ANEUPLOIDY_SCORE"):
    data = frame.dropna(subset=[variable])
    a = data.loc[data["group"] == 0, variable]
    b = data.loc[data["group"] == 1, variable]
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    summary = (f"median (IQR) concordant {a.median():.2f} ({a.quantile(.25):.2f}-{a.quantile(.75):.2f}); "
               f"discordant {b.median():.2f} ({b.quantile(.25):.2f}-{b.quantile(.75):.2f})")
    print(f"\n{variable}: {summary} | Mann-Whitney p = {p:.4f}")
    rows.append({"variable": variable, "test": "Mann-Whitney U", "n": len(data), "p": p, "summary": summary})

results = pd.DataFrame(rows)
results["p_holm"] = holm(results["p"])
results.to_csv(OUT / "discordance_characterization.csv", index=False)

print("\n" + "=" * 80 + "\nSummary (Holm-adjusted over 5 tests)")
print(results[["variable", "test", "n", "p", "p_holm"]].round(4).to_string(index=False))
print(f"\nSaved in {OUT / 'discordance_characterization.csv'}")