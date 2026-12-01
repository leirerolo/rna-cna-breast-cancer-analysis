"""
CLUSTERING EXPLORATION: survival variables of the 945 patients

For each available endpoint (OS, DSS, DFS, PFS):
- how many patients have data, how many events there are, the follow-up time and the events per
subtype, to decide if a prognosis analysis is feasible.
- event = a status that starts with "1" (cBioPortal convention, e.g.
"1:DECEASED")
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

clinical = pd.read_csv(P / "clinical_945.csv", index_col="SAMPLE_ID")
print("Survival-related columns:",
      [c for c in clinical.columns if c.startswith(("OS_", "DSS_", "DFS_", "PFS_"))])

for endpoint in ("OS", "DSS", "DFS", "PFS"):
    status_col, months_col = f"{endpoint}_STATUS", f"{endpoint}_MONTHS"
    if status_col not in clinical.columns or months_col not in clinical.columns:
        print(f"\n{endpoint}: columns not found, skipped")
        continue

    print(f"\n{'=' * 70}\n{endpoint}")
    print("Status values:")
    print(clinical[status_col].value_counts(dropna=False).to_string())

    months = pd.to_numeric(clinical[months_col], errors="coerce")
    valid = months.notna() & clinical[status_col].notna()
    event = clinical[status_col].astype(str).str.startswith("1")

    print(f"\nPatients with status and time: {int(valid.sum())} of {len(clinical)}")
    print(f"Events: {int((valid & event).sum())} | censored: {int((valid & ~event).sum())}")
    print("Follow-up (months), median / max:",
          round(float(months[valid].median()), 1), "/", round(float(months[valid].max()), 1))
    print("Events per subtype (valid patients):")
    print(pd.crosstab(clinical.loc[valid, "SUBTYPE"],
                      event[valid].map({True: "event", False: "censored"})))