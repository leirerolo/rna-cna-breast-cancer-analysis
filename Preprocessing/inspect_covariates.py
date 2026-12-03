"""
EXPLORATION: candidate clinical covariates for the survival models

column names exploration:
- age, stage, sex, race or ethnicity
- number of missing values
- most frequent values
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

clinical = pd.read_csv(P / "clinical_945.csv", index_col="SAMPLE_ID")
print("Rows:", len(clinical), "| unique patients:", clinical["PATIENT_ID"].nunique())
print("\nAll columns:")
print(clinical.columns.tolist())

keywords = ("AGE", "STAGE", "SEX", "RACE", "ETHNICITY")
candidates = [c for c in clinical.columns if any(k in c.upper() for k in keywords)]

for column in candidates:
    print("\n" + "=" * 70)
    print(column, "| dtype:", clinical[column].dtype,
          "| missing:", int(clinical[column].isna().sum()))
    if pd.api.types.is_numeric_dtype(clinical[column]):
        print(clinical[column].describe().round(1).to_string())
    else:
        print(clinical[column].value_counts(dropna=False).head(15).to_string())