"""
INTERPRETABILITY (clustering): 
Best model = k-means, k = 2, on RNA and on CNA
- highest Calinski-Harabasz in both modalities
- silhouette among the best of the methods that were not tuned on the silhouette
- no degenerate clusters 
- its clusters can be read directly from the centroids

K-means assigns a tumour to the cluster with the nearest centroid
Score of cluster c:  S_c(x) = sum_d(x, c')^2 - k * d(x, c)^2

The tumour goes to the cluster with the largest score, 
and S_c is EXACTLY linear in x:  S_c(x) = V_c . x + constant, with
V_c = 2 * (k * centroid_c - sum of all centroids). Hence:
  - model internals: the weights V_c, (the centroid differences)
  - SHAP: the exact Shapley value of gene j is V_cj * (x_j - mean_j)
    (the linear case of the SHAP theory)

Global importance = mean |SHAP| over the 945 patients
- no test set: k-means was fitted on all patients, so this describes the partition

Part 2 (regions): 
- the clusters of CNA, and the discordant vs concordant tumours (primary
definition), are compared on the ARM-LEVEL copy-number calls (data_armlevel_cna.txt), which
were not used for clustering
"""
from pathlib import Path
import re
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix

RAW = ROOT / "data" / "raw" / "brca_tcga_pan_can_atlas_2018"
MODELS = ROOT / "models" / "clustering"
RESULTS = ROOT / "results"
OUT = RESULTS / "interpretability"
FIGS = RESULTS / "figures" / "interpretability"
for folder in (OUT, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

KS = (2,) #k = 3 can be added: (2, 3)
N_TABLE = 25 #genes per cluster in the table
N_PLOT = 12   #genes in each SHAP figure
ARM_FILE = RAW / "data_armlevel_cna.txt"
DISCORDANCE_FILE = RESULTS / "clustering" / "discordance_groups.csv"
DISCORDANCE_COLUMN = "discordant_spectral_k2" #primary definition

PAM50 = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDCA1", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7",
    "KIF2C", "KNTC2", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "ORC6L",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B",
    "TYMS", "UBE2C", "UBE2T"
}


def holm(p_values):
    #Holm step-down adjusted p-values (NaN stay NaN)
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, index in enumerate(valid[np.argsort(p[valid])]):
        running = max(running, (len(valid) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def cluster_scores(X, centers):
    #S_c(x) = sum_c' d(x, c')^2 - k * d(x, c)^2 (the largest score = the nearest centroid)
    k = len(centers)
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ centers.T + (centers ** 2).sum(1)[None, :]
    return d2.sum(1, keepdims=True) - k * d2


def summary_panel(ax, phi_top, values_top, names_top, title, rng, limit):
    for y_pos in range(len(names_top)):
        ax.scatter(phi_top[:, y_pos], len(names_top) - 1 - y_pos + rng.normal(0, 0.07, len(phi_top)),
                   c=np.clip(values_top[:, y_pos], -limit, limit), cmap="coolwarm", vmin=-limit, vmax=limit,
                   s=9, alpha=0.8)
    ax.set_yticks(range(len(names_top)))
    ax.set_yticklabels(names_top[::-1])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("SHAP value (effect on the cluster score)")


# ==================================================================================
# PART 1: GENES THAT SEPARATE THE K-MEANS CLUSTERS
# ==================================================================================
data = load_clustering_data()
subtype = data["subtype"]
rng = np.random.default_rng(42)
table_rows = []

for modality in ("RNA", "CNA"):
    X = prepare_matrix(data[modality], modality)
    names = np.asarray(data[modality].columns)
    background = X.mean(axis=0)

    for k in KS:
        path = MODELS / f"kmeans_{modality}_k{k}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Models in the folder: "
                                    f"{sorted(f.name for f in MODELS.glob('*.joblib'))}")
        km = joblib.load(path)
        centers = km.cluster_centers_
        assert centers.shape == (k, X.shape[1]), "The model does not match the data matrix"

        scores = cluster_scores(X, centers)
        agreement = float((scores.argmax(1) == km.labels_).mean())
        V = 2 * (k * centers - centers.sum(axis=0))
        mean_scores = cluster_scores(background[None, :], centers)[0]
        print(f"\n{'=' * 80}\n{modality}, k = {k}: {X.shape[1]} variables, "
              f"cluster sizes {np.bincount(km.labels_).tolist()}")
        print(f"Check: the linear cluster scores reproduce the k-means labels in {agreement:.1%} of patients")
        print("Subtype composition of each cluster:")
        print(pd.crosstab(subtype.to_numpy(), km.labels_, rownames=["subtype"], colnames=["cluster"]))

        #clusters to describe: both if k > 2, only the smaller one if k = 2 (the scores are mirror images)
        targets = list(range(k)) if k > 2 else [int(np.argmin(np.bincount(km.labels_)))]
        
        #colour scale: RNA is standardised (+-2 SD); CNA is only centred, so use its own range
        limit = 2.0 if modality == "RNA" else max(0.5, round(float(np.percentile(np.abs(X), 99)), 1))
        value_label = ("Standardised expression" if modality == "RNA"
                       else "Centred log2 copy number") + " (blue low, red high)"
        fig, axes = plt.subplots(1, len(targets), figsize=(8 * len(targets), 5.5), squeeze=False,
                                 constrained_layout=True)

        for ax, c in zip(axes[0], targets):
            phi = (X - background) * V[c]
            assert np.allclose(mean_scores[c] + phi.sum(1), scores[:, c], atol=1e-6 * max(1, np.abs(scores).max())), \
                "SHAP efficiency check failed"
            importance = np.abs(phi).mean(axis=0)
            order = np.argsort(-importance)
            cumulative = np.cumsum(importance[order]) / importance.sum()
            n50, n80 = int(np.searchsorted(cumulative, 0.5)) + 1, int(np.searchsorted(cumulative, 0.8)) + 1
            
            print(f"\n--- cluster {c} (n = {int((km.labels_ == c).sum())}) ---")
            print(f"Share of the total mean |SHAP| in the top 10 / 100 / 1000 genes: "
                  f"{cumulative[9]:.1%} / {cumulative[min(99, len(order) - 1)]:.1%} / "
                  f"{cumulative[min(999, len(order) - 1)]:.1%} | genes for 50% / 80%: {n50} / {n80}")
            top = order[:N_TABLE]
            
            if modality == "RNA":
                print(f"PAM50 genes among the top {N_TABLE}"
                      f"{sum(names[g] in PAM50 for g in top)}")
            
            for rank, g in enumerate(order[:10], start=1):
                arrow = "up  " if V[c, g] > 0 else "down"
                print(f"  {rank:2d}. {names[g]:<12s} {arrow} mean|SHAP| = {importance[g]:.4f}"
                      f"{'  [PAM50]' if modality == 'RNA' and names[g] in PAM50 else ''}")
            
            for rank, g in enumerate(top, start=1):
                table_rows.append({
                    "modality": modality, "k": k, "cluster": c, "rank": rank, "gene": names[g],
                    "direction": "higher value -> toward this cluster" if V[c, g] > 0
                                 else "higher value -> away from this cluster",
                    "weight": V[c, g], "mean_abs_shap": importance[g],
                    "share_of_total": importance[g] / importance.sum(),
                    "in_pam50_list": modality == "RNA" and names[g] in PAM50,
                })
            
            top_plot = order[:N_PLOT]
            summary_panel(ax, phi[:, top_plot], X[:, top_plot], names[top_plot],
                          f"{modality}, k = {k}: cluster {c} (n = {int((km.labels_ == c).sum())})", rng, limit)
            del phi

        fig.suptitle(f"K-means on {modality}: SHAP of the cluster score (945 patients)")
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-limit, limit), cmap="coolwarm"),
                     ax=axes[0].tolist(), label=value_label)
        fig.savefig(FIGS / f"kmeans_{modality}_k{k}_shap.png", dpi=200)
        plt.close(fig)

genes = pd.DataFrame(table_rows)
genes.to_csv(OUT / "kmeans_genes_k2.csv", index=False)

#optional consistency check with the supervised classifier
svm_file = OUT / "svm_RNA_genes_by_subtype.csv"
if svm_file.exists():
    svm_genes = set(pd.read_csv(svm_file)["gene"])
    for (modality, k, c), group in genes[genes["modality"] == "RNA"].groupby(["modality", "k", "cluster"]):
        shared = [g for g in group["gene"] if g in svm_genes]
        print(f"\nRNA cluster {c}: {len(shared)} of its top {len(group)} genes are also among the top genes of "
              f"the SVM for some subtype: {shared[:10]}")


# ==================================================================================
# PART 2: REGIONS (ARM-LEVEL COPY NUMBER)
# ==================================================================================
print(f"\n{'=' * 80}\nREGIONS: arm-level copy number")
try:
    arm_raw = pd.read_csv(ARM_FILE, sep="\t", low_memory=False)
    sample_cols = [c for c in arm_raw.columns if str(c).startswith("TCGA-")]
    if not sample_cols:
        raise ValueError("no sample columns starting with 'TCGA-'")
    
    id_cols = [c for c in arm_raw.columns if c not in sample_cols]
    name_col = "NAME" if "NAME" in arm_raw.columns else id_cols[0]
    print(f"File read: {len(arm_raw)} rows, {len(sample_cols)} samples, identifier columns {id_cols}")
    print("First arm names:", arm_raw[name_col].astype(str).head(8).tolist())

    values = arm_raw[sample_cols]
    if not all(pd.api.types.is_numeric_dtype(values[c]) for c in sample_cols):
        values = values.apply(lambda col: col.astype(str).str.strip().str.lower()
                              .map({"gain": 1, "loss": -1, "unchanged": 0, "neutral": 0}))
    
    arm_scores = values.apply(pd.to_numeric, errors="coerce").T
    arm_scores.columns = arm_raw[name_col].astype(str).to_numpy()
    observed = set(np.unique(arm_scores.to_numpy()[~np.isnan(arm_scores.to_numpy())]))
    print("Values found after conversion:", sorted(int(v) for v in observed), "| missing:",
          f"{arm_scores.isna().mean().mean():.1%}")
    
    if not observed:
        raise ValueError("all values are missing after conversion (expected Gain/Loss/Unchanged or -1/0/1)")
    if not observed <= {-1, 0, 1}:
        raise ValueError(f"unexpected values {sorted(observed)} (expected -1, 0, 1)")

    if not set(arm_scores.index) & set(subtype.index): #maybe patient IDs instead of sample IDs
        to_sample = {pid: sid for sid, pid in data["clinical"]["PATIENT_ID"].items()}
        arm_scores.index = [to_sample.get(str(i)[:12], i) for i in arm_scores.index]
    arm_scores = arm_scores.reindex(subtype.index)
    n_arm = int(arm_scores.notna().any(axis=1).sum())
    if n_arm == 0:
        raise ValueError("none of the 945 patients appears in the arm-level file (check the sample IDs)")
    print(f"Patients of the 945 with arm-level data: {n_arm}")

    def arm_order(name):
        match = re.match(r"^(\d+|X|Y)([pq])", name)
        if not match:
            return (99, name)
        chrom = {"X": 23, "Y": 24}.get(match.group(1)) or int(match.group(1))
        return (chrom, match.group(2))

    def compare(group, label):
        #mean arm score (gain = +1, loss = -1) of group 1 minus group 0, Mann-Whitney, Holm
        rows = []
        
        for arm in arm_scores.columns:
            a = arm_scores.loc[group == 0, arm].dropna()
            b = arm_scores.loc[group == 1, arm].dropna()
            p = np.nan
            if len(a) >= 10 and len(b) >= 10 and pd.concat([a, b]).nunique() > 1:
                p = mannwhitneyu(a, b, alternative="two-sided").pvalue
            rows.append({"comparison": label, "arm": arm, "n_group0": len(a), "n_group1": len(b),
                         "mean_group0": a.mean(), "mean_group1": b.mean(),
                         "difference": b.mean() - a.mean(), "p": p})
        
        result = pd.DataFrame(rows)
        result["p_holm"] = holm(result["p"])
        return result

    comparisons = {}
    cna_labels = pd.Series(joblib.load(MODELS / "kmeans_CNA_k2.joblib").labels_, index=subtype.index)
    comparisons["CNA k-means cluster 1 minus cluster 0"] = compare(cna_labels, "CNA k-means cluster 1 minus cluster 0")
    
    if DISCORDANCE_FILE.exists():
        discordant = pd.read_csv(DISCORDANCE_FILE, index_col="sample_id")[DISCORDANCE_COLUMN].reindex(subtype.index)
        comparisons["Discordant minus concordant"] = compare(discordant, "Discordant minus concordant")
    else:
        print(f"{DISCORDANCE_FILE} not found: discordant vs concordant comparison skipped")

    all_arms = pd.concat(comparisons.values(), ignore_index=True)
    all_arms.to_csv(OUT / "kmeans_armlevel_comparisons.csv", index=False)

    fig, axes = plt.subplots(len(comparisons), 1, figsize=(12, 3.6 * len(comparisons)), squeeze=False)
    for ax, (label, result) in zip(axes[:, 0], comparisons.items()):
        result = result.iloc[sorted(range(len(result)), key=lambda i: arm_order(result["arm"].iloc[i]))]
        significant = (result["p_holm"] < 0.05).to_numpy()
        ax.bar(range(len(result)), result["difference"], color=np.where(significant, "tab:red", "lightgrey"))
        ax.set_xticks(range(len(result)))
        ax.set_xticklabels(result["arm"], rotation=90, fontsize=7)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("Mean arm score difference\n(gain +1, loss -1)")
        ax.set_title(f"{label} (red: Holm p < 0.05)")
    
    fig.tight_layout()
    fig.savefig(FIGS / "kmeans_armlevel.png", dpi=200)
    plt.close(fig)

    for label, result in comparisons.items():
        top = result.reindex(result["difference"].abs().sort_values(ascending=False).index).head(8)
        print(f"\n{label}: arms with the largest difference")
        print(top[["arm", "mean_group0", "mean_group1", "difference", "p", "p_holm"]].round(4).to_string(index=False))
        print(f"Arms with Holm p < 0.05: {int((result['p_holm'] < 0.05).sum())} of {len(result)}")

except Exception as error:
    print(f"Arm-level part skipped: {type(error).__name__}: {error}")

print(f"\nTables saved in {OUT}\nFigures saved in {FIGS}")