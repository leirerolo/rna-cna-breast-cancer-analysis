"""
CLUSTERING - AGGLOMERATIVE HIERARCHICAL (WARD)

- RNA and CNA analysed independently, with ALL variables
- k = 2 and k = 3
- Linkage: Ward (Euclidean distance)
- RNA: log2(x + 1), standardised | CNA: log2, continuous, centred

Evaluation:
- Hopkins: see the k-means script (same matrices)
- Silhouette, Calinski-Harabasz, Davies-Bouldin
- ARI and AMI with PAM50 subtype (descriptive only)
- Cluster sizes
- Agreement between the RNA and CNA clusterings (ARI and AMI + bootstrap intervals)

Visualization:
- 2-component PCA of the same matrix used for clustering,
  coloured by PAM50 subtype and by hierarchical cluster
"""

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # no window: it only writes image files
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix

OUT = ROOT / "results" / "clustering"
FIGS = ROOT / "results" / "figures" / "clustering"
MODELS = ROOT / "models" / "clustering"
for folder in (OUT, FIGS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = (2, 3)
BOOTSTRAP_REPEATS = 1000 #for the RNA vs CNA agreement; it resamples fixed labels

SUBTYPE_COLORS = {
    "BRCA_Basal": "tab:red",
    "BRCA_Her2": "tab:green",
    "BRCA_LumA": "tab:blue",
    "BRCA_LumB": "tab:orange",
}


# ==================================================================================
# BOOTSTRAP: AGREEMENT BETWEEN RNA AND CNA
# ==================================================================================
#paired bootstrap over patients with the cluster labels kept FIXED: it gives the
#uncertainty due to the patient sample, not due to refitting the clustering
def bootstrap_modality_agreement(labels_rna, labels_cna,
                                 repeats=BOOTSTRAP_REPEATS, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(labels_rna)
    ari_vals, ami_vals = [], []

    for _ in range(repeats):
        idx = rng.choice(n, size=n, replace=True)
        ari_vals.append(adjusted_rand_score(labels_rna[idx], labels_cna[idx]))
        ami_vals.append(adjusted_mutual_info_score(labels_rna[idx], labels_cna[idx]))

    result = {}
    for name, values in (("ari", ari_vals), ("ami", ami_vals)):
        result[f"{name}_mean"] = float(np.mean(values))
        result[f"{name}_ci_lower"] = float(np.percentile(values, 2.5))
        result[f"{name}_ci_upper"] = float(np.percentile(values, 97.5))
    return result


# ==================================================================================
# DATA
# ==================================================================================
t_start = time.time()
data = load_clustering_data()
subtype = data["subtype"]
sample_ids = subtype.index

labels, coords, ratios, metric_rows = {}, {}, {}, []

# ==================================================================================
# CLUSTERING PER MODALITY
# ==================================================================================
for modality in ("RNA", "CNA"):
    print(f"\n{'=' * 80}\n{modality}: {data[modality].shape[1]} variables, "
          f"{len(sample_ids)} samples  [{time.time() - t_start:.0f}s]", flush=True)

    X = prepare_matrix(data[modality], modality)
    if not np.isfinite(X).all():
        raise ValueError(f"{modality} contains NaN or infinite values.")

    #2-component PCA of the same matrix, only to visualise
    pca = PCA(n_components=2, random_state=SEED)
    coords[modality] = pca.fit_transform(X)
    ratios[modality] = pca.explained_variance_ratio_
    print(f"PCA: PC1 {ratios[modality][0]:.1%} | PC2 {ratios[modality][1]:.1%}")

    lab = pd.DataFrame(index=sample_ids)

    for k in KS:
        hc = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        cluster_labels = hc.fit_predict(X)
        lab[f"k{k}"] = cluster_labels
        joblib.dump(hc, MODELS / f"hierarchical_{modality}_k{k}.joblib")

        sizes = pd.Series(cluster_labels).value_counts().sort_index().to_dict()
        row = {
            "modality": modality,
            "k": k,
            "linkage": "ward",
            "silhouette": silhouette_score(X, cluster_labels),
            "calinski_harabasz": calinski_harabasz_score(X, cluster_labels),
            "davies_bouldin": davies_bouldin_score(X, cluster_labels),
            "ari_vs_subtype_descriptive": adjusted_rand_score(subtype, cluster_labels),
            "ami_vs_subtype_descriptive": adjusted_mutual_info_score(subtype, cluster_labels),
            "cluster_sizes": str(sizes),
        }
        metric_rows.append(row)

        print(f"\n--- {modality}: k = {k} ---  [{time.time() - t_start:.0f}s]", flush=True)
        print(f"Cluster sizes: {sizes}")
        print(f"Silhouette: {row['silhouette']:.3f} | "
              f"Calinski-Harabasz: {row['calinski_harabasz']:.1f} | "
              f"Davies-Bouldin: {row['davies_bouldin']:.3f}")
        print(f"ARI with PAM50 (descriptive only): {row['ari_vs_subtype_descriptive']:.3f}")
        print(pd.crosstab(subtype, lab[f"k{k}"]))

    labels[modality] = lab
    lab.rename_axis("sample_id").to_csv(OUT / f"labels_hierarchical_{modality}.csv")

pd.DataFrame(metric_rows).to_csv(OUT / "hierarchical_results.csv", index=False)

# ==================================================================================
# AGREEMENT BETWEEN RNA AND CNA CLUSTERINGS
# ==================================================================================
print(f"\n{'=' * 80}\nRNA vs CNA clusterings (cluster numbers are arbitrary: use ARI / contingency)")
agreement_rows = []

for k in KS:
    labels_rna = labels["RNA"][f"k{k}"].to_numpy()
    labels_cna = labels["CNA"][f"k{k}"].to_numpy()

    ari = adjusted_rand_score(labels_rna, labels_cna)
    ami = adjusted_mutual_info_score(labels_rna, labels_cna)
    boot = bootstrap_modality_agreement(labels_rna, labels_cna)
    agreement_rows.append({
        "k": k,
        "ari_rna_cna": ari,
        "bootstrap_ari_mean": boot["ari_mean"],
        "bootstrap_ari_ci_lower": boot["ari_ci_lower"],
        "bootstrap_ari_ci_upper": boot["ari_ci_upper"],
        "ami_rna_cna": ami,
        "bootstrap_ami_mean": boot["ami_mean"],
        "bootstrap_ami_ci_lower": boot["ami_ci_lower"],
        "bootstrap_ami_ci_upper": boot["ami_ci_upper"],
    })

    print(f"\nk = {k}: ARI(RNA, CNA) = {ari:.3f} "
          f"(bootstrap 95% CI: {boot['ari_ci_lower']:.3f} to {boot['ari_ci_upper']:.3f}) | "
          f"AMI = {ami:.3f}")
    print(pd.crosstab(labels["RNA"][f"k{k}"].rename("RNA cluster"),
                      labels["CNA"][f"k{k}"].rename("CNA cluster")))

pd.DataFrame(agreement_rows).to_csv(OUT / "hierarchical_rna_cna_agreement.csv", index=False)

# ==================================================================================
# FIGURE: rows = modality; columns = subtype | k=2 | k=3 (same PCA projection)
# ==================================================================================
fig, axes = plt.subplots(2, 1 + len(KS), figsize=(5.8 * (1 + len(KS)), 10))

for row_i, modality in enumerate(("RNA", "CNA")):
    xy, ratio = coords[modality], ratios[modality]

    ax = axes[row_i, 0]
    for name, color in SUBTYPE_COLORS.items():
        mask = (subtype == name).to_numpy()
        ax.scatter(xy[mask, 0], xy[mask, 1], s=14, alpha=0.7, color=color,
                   label=f"{name.replace('BRCA_', '')} (n={mask.sum()})")
    ax.set_title(f"{modality}: PAM50 subtype")
    ax.legend(fontsize=8)

    for col, k in enumerate(KS, start=1):
        ax = axes[row_i, col]
        cluster = labels[modality][f"k{k}"].to_numpy()
        for c in range(k):
            mask = cluster == c
            ax.scatter(xy[mask, 0], xy[mask, 1], s=14, alpha=0.7, color=f"C{c}",
                       label=f"cluster {c} (n={mask.sum()})")
        ax.set_title(f"{modality}: Hierarchical (Ward), k = {k}")
        ax.legend(fontsize=8)

    for ax in axes[row_i]:
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")

fig.suptitle("PCA of all variables, coloured by PAM50 subtype and Hierarchical cluster")
fig.tight_layout()
fig.savefig(FIGS / "hierarchical_pca_overview.png", dpi=200)
plt.close(fig)

print(f"\nDone in {time.time() - t_start:.0f}s"
      f"\nResults saved in: {OUT}\nFigures saved in: {FIGS}\nModels saved in: {MODELS}")