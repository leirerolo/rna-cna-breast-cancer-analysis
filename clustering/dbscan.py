"""DBSCAN for the BRCA RNA/CNA clustering project.

Uses the exact shared K-Means data loader and normalization, but fits DBSCAN
on PCA-reduced matrices to mitigate distance concentration in high dimensions.
This is an EXPLORATORY density-clustering analysis: no fixed k=2 or k=3.

Outputs: parameter search, final labels/metrics, stability to subsampling,
RNA/CNA agreement, descriptive discordance and candidate features, PCA plots.

Run from the repository after installing numpy pandas scikit-learn matplotlib joblib:
    python clustering/dbscan.py
"""

from pathlib import Path
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score,
    davies_bouldin_score, silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix

OUT = ROOT / "results" / "clustering" / "dbscan_pca_adjusted"
FIGS = ROOT / "results" / "figures" / "clustering" / "dbscan_pca_adjusted"
MODELS = ROOT / "models" / "clustering" / "dbscan_pca_adjusted"
for path in (OUT, FIGS, MODELS):
    path.mkdir(parents=True, exist_ok=True)

SEED = 42
PCA_COMPONENTS = 20
MIN_SAMPLES_OPTIONS = (5, 10, 20)
# Adjusted search: previously q>=0.70 yielded only one cluster.
# Identical quantiles for RNA and CNA and both PCA configurations.
# A lower eps can create multiple small clusters and more noise; filters remain fixed.
EPS_QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98)
N_SUBSAMPLES = 30
SUBSAMPLE_FRACTION = 0.80
MIN_CLUSTER_SIZE = 15
MAX_NOISE_FRACTION = 0.50
MAX_LARGEST_CLUSTER_FRACTION = 0.90


def describe_clustering(X, y, subtype):
    """Metrics on assigned patients only; -1 is DBSCAN noise, not a cluster."""
    assigned = y >= 0
    unique, sizes = np.unique(y[assigned], return_counts=True)
    n_clusters = len(unique)
    n_noise = int((~assigned).sum())
    metrics = {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_fraction": float(n_noise / len(y)),
        "cluster_sizes": str(dict(zip(unique.astype(int), sizes.astype(int)))),
        "largest_cluster_fraction_assigned": float(sizes.max() / assigned.sum()) if n_clusters else np.nan,
        "smallest_cluster": int(sizes.min()) if n_clusters else 0,
        "silhouette_assigned": np.nan,
        "calinski_harabasz_assigned": np.nan,
        "davies_bouldin_assigned": np.nan,
        "ari_vs_pam50_assigned_descriptive": np.nan,
    }
    # Silhouette requires 2 <= clusters <= assigned points-1.
    if n_clusters >= 2 and assigned.sum() > n_clusters:
        metrics["silhouette_assigned"] = float(silhouette_score(X[assigned], y[assigned]))
        metrics["calinski_harabasz_assigned"] = float(calinski_harabasz_score(X[assigned], y[assigned]))
        metrics["davies_bouldin_assigned"] = float(davies_bouldin_score(X[assigned], y[assigned]))
        metrics["ari_vs_pam50_assigned_descriptive"] = float(
            adjusted_rand_score(subtype[assigned], y[assigned])
        )
    return metrics


def eps_grid(X, min_samples):
    # kth nearest neighbor, including self. Use data-specific distance scales.
    distances = NearestNeighbors(n_neighbors=min_samples, n_jobs=-1).fit(X).kneighbors(X)[0][:, -1]
    return sorted(set(np.round(np.quantile(distances, EPS_QUANTILES), 6)))


def select_dbscan(X, subtype, modality):
    """Exploratory search; selection does not use PAM50 labels."""
    rows = []
    for min_samples in MIN_SAMPLES_OPTIONS:
        for eps in eps_grid(X, min_samples):
            y = DBSCAN(eps=float(eps), min_samples=min_samples, n_jobs=-1).fit_predict(X)
            metrics = describe_clustering(X, y, subtype)
            eligible = (
                2 <= metrics["n_clusters"] <= 10
                and metrics["smallest_cluster"] >= MIN_CLUSTER_SIZE
                and metrics["noise_fraction"] <= MAX_NOISE_FRACTION
                and metrics["largest_cluster_fraction_assigned"] <= MAX_LARGEST_CLUSTER_FRACTION
                and np.isfinite(metrics["silhouette_assigned"])
            )
            rows.append({"modality": modality, "pca_components": X.shape[1],
                         "eps": eps, "min_samples": min_samples,
                         "eligible": eligible, **metrics})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"dbscan_search_{modality}.csv", index=False)
    valid = table[table["eligible"]]
    if valid.empty:
        print(f"WARNING: {modality} produced no eligible DBSCAN configuration. "
              "Do not force a cluster interpretation; inspect search CSV.")
        return None, table
    # Selection is exploratory and based only on clustering, never on PAM50 labels.
    # Note: Silhouette excludes noise; interpret alongside coverage and stability.
    # Favor silhouette among non-trivial, limited-noise, sufficiently sized clusters.
    # All choices are exploratory; report the selection criteria in the paper.
    best = valid.sort_values(["silhouette_assigned", "noise_fraction"],
                             ascending=[False, True]).iloc[0]
    return best, table


def subsample_stability(X, full_labels, eps, min_samples, modality):
    """ARI between original DBSCAN labels and a refit on 80% of patients.

    Compare identical sampled patients (no matching of arbitrary cluster IDs needed).
    -1 (noise) is included in ARI; report this explicitly.
    """
    rng = np.random.default_rng(SEED)
    n = len(X)
    rows = []
    for trial in range(N_SUBSAMPLES):
        ids = np.sort(rng.choice(n, size=int(SUBSAMPLE_FRACTION * n), replace=False))
        refit_labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X[ids])
        rows.append({"modality": modality, "repetition": trial + 1,
                     "stability_ari": adjusted_rand_score(full_labels[ids], refit_labels),
                     "refit_n_clusters": len(set(refit_labels) - {-1}),
                     "refit_noise_fraction": float((refit_labels == -1).mean())})
    return pd.DataFrame(rows)


def bootstrap_ari(labels_rna, labels_cna, repeats=1000):
    """Patient-level fixed-label bootstrap, same approach as shared K-Means code.
    This quantifies sample uncertainty, not cluster refitting uncertainty.
    """
    rng = np.random.default_rng(SEED)
    n = len(labels_rna)
    values = np.empty(repeats)
    for i in range(repeats):
        ids = rng.choice(n, n, replace=True)
        values[i] = adjusted_rand_score(labels_rna[ids], labels_cna[ids])
    return float(values.mean()), *np.percentile(values, [2.5, 97.5]).tolist()


def plot_pca(xy, y, modality, result_name):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for cluster in sorted(set(y)):
        mask = y == cluster
        if cluster == -1:
            ax.scatter(xy[mask, 0], xy[mask, 1], s=15, color="gray", alpha=0.5,
                       marker="x", label=f"Noise (n={mask.sum()})")
        else:
            ax.scatter(xy[mask, 0], xy[mask, 1], s=16, alpha=0.75,
                       label=f"Cluster {cluster} (n={mask.sum()})")
    ax.set(title=f"DBSCAN – {modality} (PCA visualization)", xlabel="PC1", ylabel="PC2")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGS / result_name, dpi=180)
    plt.close(fig)


def descriptive_features(data, status, top_n=20):
    """Exploratory feature ranking: standardized mean difference for discordance group.

    Note: ranking is descriptive, not a test of biological significance.
    Features are ranked on shared preprocessed matrices; there is no clinical test.
    """
    is_group = (status == "noise_discordant").to_numpy()
    if min(is_group.sum(), (~is_group).sum()) < 10:
        return
    for modality in ("RNA", "CNA"):
        X = prepare_matrix(data[modality], modality)
        a, b = X[is_group], X[~is_group]
        # Cohen's d with pooled within-group SD. Handle constant features.
        variance = ((len(a) - 1) * a.var(axis=0, ddof=1)
                    + (len(b) - 1) * b.var(axis=0, ddof=1)) / (len(a) + len(b) - 2)
        sd = np.sqrt(np.maximum(variance, 0))
        delta = a.mean(axis=0) - b.mean(axis=0)
        effect = np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 1e-12)
        chosen = np.argsort(-np.abs(effect))[:top_n]
        pd.DataFrame({"gene_or_region": data[modality].columns[chosen],
                      "standardized_mean_difference": effect[chosen],
                      "absolute_difference": np.abs(effect[chosen])}).to_csv(
            OUT / f"dbscan_noise_discordance_features_{modality}.csv", index=False)


def main():
    t0 = time.time()
    data = load_clustering_data()
    subtype = data["subtype"]
    sample_ids = subtype.index
    labels = {}
    result_rows = []
    stability_tables = []

    for modality in ("RNA", "CNA"):
        X_full = prepare_matrix(data[modality], modality)
        if not np.isfinite(X_full).all():
            raise ValueError(f"Invalid values in {modality}")
        # Unlike the K-Means PCA, this PCA is used for FITTING, not only plots.
        n_pc = min(PCA_COMPONENTS, X_full.shape[0] - 1, X_full.shape[1])
        pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=SEED)
        X = pca.fit_transform(X_full)
        joblib.dump(pca, MODELS / f"dbscan_pca_{modality}.joblib")
        np.save(OUT / f"dbscan_pca_scores_{modality}.npy", X)
        print(f"{modality}: {len(X)} patients, {X_full.shape[1]} original features, "
              f"{n_pc} PCA components ({sum(pca.explained_variance_ratio_):.1%} variance)", flush=True)

        best, table = select_dbscan(X, subtype.to_numpy(), modality)
        if best is None:
            # No selected configuration: do NOT label every patient as noise.
            # Noise (-1) is only meaningful after fitting a selected model.
            labels[modality] = None
            result_rows.append({"modality": modality, "selection_status": "no_eligible_configuration",
                                "search_candidates": len(table)})
            continue
        eps, min_samples = float(best["eps"]), int(best["min_samples"])
        model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        y = model.fit_predict(X)
        joblib.dump(model, MODELS / f"dbscan_{modality}.joblib")
        labels[modality] = y
        metrics = describe_clustering(X, y, subtype.to_numpy())
        result_rows.append({"modality": modality, "selection_status": "selected",
                            "search_candidates": len(table), "pca_components": n_pc,
                            "explained_variance_ratio": sum(pca.explained_variance_ratio_),
                            "eps": eps, "min_samples": min_samples, **metrics})
        stability = subsample_stability(X, y, eps, min_samples, modality)
        stability_tables.append(stability)
        print(f"  eps={eps:.4f}, min_samples={min_samples}, "
              f"clusters={metrics['n_clusters']}, noise={metrics['noise_fraction']:.1%}, "
              f"silhouette={metrics['silhouette_assigned']:.3f}, "
              f"stability ARI={stability['stability_ari'].mean():.3f}", flush=True)
        print(pd.crosstab(pd.Series(subtype.to_numpy(), name="PAM50"),
                          pd.Series(y, name="DBSCAN cluster")))
        plot_pca(X[:, :2], y, modality, f"dbscan_pca_{modality}.png")

    pd.DataFrame(result_rows).to_csv(OUT / "dbscan_results.csv", index=False)
    if stability_tables:
        pd.concat(stability_tables, ignore_index=True).to_csv(
            OUT / "dbscan_stability.csv", index=False)

    # Missing labels are NA (no model selected), never -1 (genuine DBSCAN noise).
    def labels_or_na(modality):
        y = labels.get(modality)
        return pd.array(y if y is not None else [pd.NA] * len(sample_ids), dtype="Int64")

    lab = pd.DataFrame({"RNA_cluster": labels_or_na("RNA"),
                        "CNA_cluster": labels_or_na("CNA")}, index=sample_ids)
    lab.index.name = "sample_id"
    lab["PAM50_descriptive"] = subtype
    # Discordance here means NOISE in exactly one modality. It is not complete
    # disagreement between RNA/CNA partitions (which is assessed with ARI).
    both_valid = all(labels.get(m) is not None for m in ("RNA", "CNA"))
    if both_valid:
        rna_noise = (lab["RNA_cluster"] == -1).to_numpy(dtype=bool)
        cna_noise = (lab["CNA_cluster"] == -1).to_numpy(dtype=bool)
        lab["noise_discordance_status"] = np.select(
            [rna_noise & ~cna_noise, ~rna_noise & cna_noise, rna_noise & cna_noise],
            ["noise_discordant", "noise_discordant", "both_noise"],
            default="both_assigned")
    else:
        lab["noise_discordance_status"] = "not_evaluated"
    lab.to_csv(OUT / "dbscan_patient_labels.csv")

    if both_valid:
        ari = adjusted_rand_score(labels["RNA"], labels["CNA"])
        boot_mean, lo, hi = bootstrap_ari(labels["RNA"], labels["CNA"])
        pd.DataFrame([{"ari_rna_cna_including_noise": ari,
                       "bootstrap_ari_mean": boot_mean,
                       "bootstrap_ci_lower": lo, "bootstrap_ci_upper": hi,
                       "noise_discordant_n": int((lab["noise_discordance_status"] == "noise_discordant").sum())}]).to_csv(
            OUT / "dbscan_rna_cna_agreement.csv", index=False)
        print(f"RNA/CNA ARI (including noise): {ari:.3f}; bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")
        descriptive_features(data, lab["noise_discordance_status"])
    else:
        print("WARNING: at least one modality has no valid DBSCAN solution; "
              "cross-modal agreement and feature ranking were not calculated.")

    print(f"Done in {time.time() - t0:.1f}s. CSV: {OUT}; plots: {FIGS}")


if __name__ == "__main__":
    main()
