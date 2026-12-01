"""
CLUSTERING (shared module): RNA (log2(x+1)) and CNA (log2, continuous) for the
945 patients, with ALL variables, plus the PAM50 subtype.

- subtype only for describing the results, never as input or objective
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"


#Dictionary with RNA and CNA data frames (rows = samples, cols = genes)
#and also the subtype series and the clinical table (SAMPLE_ID, PATIENT_ID, SUBTYPE)

def load_clustering_data():
    clinical = pd.read_csv(P / "clinical_945.csv",
                           usecols=["SAMPLE_ID", "PATIENT_ID", "SUBTYPE"],
                           index_col="SAMPLE_ID")
    rna = pd.read_parquet(P / "rna_log2.parquet")
    cna = pd.read_parquet(P / "cna_log2_raw.parquet")

    for name, df in [("RNA", rna), ("CNA log2", cna)]:
        assert df.index.equals(clinical.index), f"{name}: samples differ from clinical table"
        assert not df.isna().any().any(), f"{name} has NaN values"

    return {"RNA": rna, "CNA": cna, "subtype": clinical["SUBTYPE"], "clinical": clinical}


#Matrix for distance-based methods 
#RNA: every gene is standardised, because genes have very different scales
#CNA: it's centered, because all genes are already log2 ratios on the same scale
#(standardising near-constant genes would blow their noise up)
def prepare_matrix(df, modality):
    values = df.to_numpy(dtype=np.float64)
    if modality == "RNA":
        return StandardScaler().fit_transform(values)
    if modality == "CNA":
        return values - values.mean(axis=0)
    raise ValueError("modality must be 'RNA' or 'CNA'")