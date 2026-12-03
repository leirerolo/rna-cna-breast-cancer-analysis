"""
SURVIVAL ANALYSIS PREPARATION: 
clinical covariates and survival endpoints for the Cox models

Covariates: 
- age (in units of 10 years) -> interpretability
- stage (grouped as I / II / III-IV) -> to avoid few samples in IV, and subgroups Ia, IIb...
- PAM50 subtype (reference level LumA, to be set in the model script)
- Endpoints: OS (principal) and PFS (secondary) -> time in months and event 0/1.

Cleaning:
- Stage "X" and missing stage  set to NaN 
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

clinical = pd.read_csv(P / "clinical_945.csv", index_col="SAMPLE_ID")
assert clinical["PATIENT_ID"].is_unique, "More than one sample per patient"


def group_stage(value):
    #I (I, IA, IB) / II (II, IIA, IIB) / III-IV (III, IIIA-C, IV)
    if pd.isna(value):
        return np.nan
    v = str(value).upper().replace("STAGE", "").strip()
    if v in ("I", "IA", "IB"):
        return "I"
    if v in ("II", "IIA", "IIB"):
        return "II"
    if v in ("III", "IIIA", "IIIB", "IIIC", "IV"):
        return "III-IV"
    if v == "X":
        return np.nan
    raise ValueError(f"Unexpected stage value: {value!r}")


def to_event(status):
    #status such as '1:DECEASED' / '0:LIVING' -> 1.0 / 0.0 (NaN stays NaN)
    if pd.isna(status):
        return np.nan
    return float(str(status).startswith("1"))


covariates = pd.DataFrame(index=clinical.index)
covariates["PATIENT_ID"] = clinical["PATIENT_ID"]
covariates["SUBTYPE"] = clinical["SUBTYPE"]
covariates["AGE"] = clinical["AGE"]
covariates["AGE_10Y"] = clinical["AGE"] / 10
covariates["STAGE_GROUP"] = clinical["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(group_stage)

for endpoint in ("OS", "PFS"):
    covariates[f"{endpoint}_MONTHS"] = pd.to_numeric(clinical[f"{endpoint}_MONTHS"], errors="coerce")
    covariates[f"{endpoint}_EVENT"] = clinical[f"{endpoint}_STATUS"].map(to_event)

covariates["COMPLETE_CASE"] = covariates["STAGE_GROUP"].notna()
covariates.to_csv(P / "clinical_covariates.csv")


# ==================================================================================
# CHECKS
# ==================================================================================
print("Rows:", len(covariates), "| unique patients:", covariates["PATIENT_ID"].nunique())
print("\nStaging edition (to see whether definitions differ between patients):")
print(clinical["AJCC_STAGING_EDITION"].value_counts(dropna=False).to_string())

print("\nStage group:")
print(covariates["STAGE_GROUP"].value_counts(dropna=False).to_string())
print(f"\nComplete cases: {int(covariates['COMPLETE_CASE'].sum())} of {len(covariates)}")

N_PARAMETERS = 1 + 3 + 2   # age + 3 subtype dummies + 2 stage dummies
cc = covariates[covariates["COMPLETE_CASE"]]

for endpoint in ("OS", "PFS"):
    months, event = cc[f"{endpoint}_MONTHS"], cc[f"{endpoint}_EVENT"]
    valid = months.notna() & event.notna()
    n_events = int(event[valid].sum())
    print(f"\n{'=' * 70}\n{endpoint} (complete cases with time and status)")
    print(f"Patients: {int(valid.sum())} | events: {n_events} | "
          f"zero or negative times: {int((months[valid] <= 0).sum())}")
    print(f"Events per model parameter ({N_PARAMETERS} parameters): "
          f"{n_events / N_PARAMETERS:.1f}  (rule of thumb: about 10 or more)")
    print("Events by stage group:")
    print(pd.crosstab(cc.loc[valid, "STAGE_GROUP"], event[valid].map({1.0: "event", 0.0: "censored"})))
    print("Events by subtype:")
    print(pd.crosstab(cc.loc[valid, "SUBTYPE"], event[valid].map({1.0: "event", 0.0: "censored"})))

print(f"\nSaved in {P / 'clinical_covariates.csv'}")

#we have found patients with time 0 or negative
#inspection to see if we must exclude them:
c = pd.read_csv("data/processed/clinical_covariates.csv", index_col="SAMPLE_ID")
print(c.loc[c["OS_MONTHS"] <= 0, ["SUBTYPE", "STAGE_GROUP", "OS_MONTHS", "OS_EVENT", "PFS_MONTHS", "PFS_EVENT"]])