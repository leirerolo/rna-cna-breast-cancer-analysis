"""
CLUSTERING - BIRCH

- RNA and CNA analysed independently, with ALL variables
- k = 2 and k = 3
- RNA: log2(x + 1), standardised | CNA: log2, continuous, centred
- Thresholds scaled to the median positive pairwise distance within each modality

Evaluation:
- Silhouette to select the threshold for each modality and k
- Calinski-Harabasz, Davies-Bouldin and cluster sizes
- ARI with PAM50 subtype (descriptive only)
- Agreement between the RNA and CNA clusterings (ARI + bootstrap interval)
- Pearson chi-square, Cramer's V and discordant samples after cluster matching

Outputs:
- Threshold comparison, selected models and per-sample labels
- Cluster metrics and RNA-CNA agreement tables
- Discordant sample lists for k = 2 and k = 3
"""

from math import ceil
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2_contingency, random_table
from sklearn.cluster import Birch
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix

OUT = ROOT / "results" / "clustering"
MODELS = ROOT / "Models" / "clustering"

MODALITIES = ("RNA", "CNA")
KS = (2, 3)
BRANCHING_FACTOR = 50  # maximum number of subclusters in each tree node
THRESHOLD_FACTORS = (0.25, 0.40, 0.55, 0.70, 0.85)
MIN_CLUSTER_FRACTION = 0.05  # candidates with a cluster below this fraction of the cohort are discarded
SEED = 42
BOOTSTRAP_REPEATS = 1000  # resamples the assignments for the RNA vs CNA agreement
CHI2_RESAMPLES = 19999  # fixed-margin tables for the sparse-count Pearson test


# ==================================================================================
# CLUSTER EVALUATION PER MODALITY
# ==================================================================================
def evaluate_partition(matrix, labels, subtype, distances=None):
    if distances is None:
        silhouette = silhouette_score(matrix, labels)
    else:
        silhouette = silhouette_score(distances, labels, metric="precomputed")

    # PAM50 is a descriptive comparison over samples with a known subtype.
    known_subtype = subtype.notna().to_numpy()
    ari = np.nan
    if known_subtype.sum() >= 2:
        ari = adjusted_rand_score(subtype[known_subtype], labels[known_subtype])
    return {
        "silhouette": silhouette,
        "calinski_harabasz": calinski_harabasz_score(matrix, labels),
        "davies_bouldin": davies_bouldin_score(matrix, labels),
        "ari_vs_pam50": ari,
    }


# ==================================================================================
# THRESHOLD SELECTION PER MODALITY
# ==================================================================================
# Build one tree per threshold and compare the resulting labels for each k.
def evaluate_candidates(matrix, subtype, modality):
    min_cluster_size_required = ceil(MIN_CLUSTER_FRACTION * matrix.shape[0])
    pair_distances = pdist(matrix, metric="euclidean")
    positive_distances = pair_distances[pair_distances > 0]
    if positive_distances.size == 0:
        raise ValueError(f"{modality} has no distinct samples after preprocessing.")

    # Thresholds are radii in the preprocessed feature space.
    distance_scale = np.median(positive_distances)
    # Reuse the sample distances for all silhouette calculations in this modality.
    distances = squareform(pair_distances)
    rows = []
    selected = {}

    for factor in THRESHOLD_FACTORS:
        threshold = float(factor * distance_scale)
        tree = Birch(threshold=threshold, branching_factor=BRANCHING_FACTOR, n_clusters=None)
        subcluster_ids = tree.fit_predict(matrix)
        n_subclusters = len(tree.subcluster_centers_)

        for k in KS:
            row = {
                "modality": modality,
                "k": k,
                "n_samples": matrix.shape[0],
                "n_features": matrix.shape[1],
                "threshold_factor": factor,
                "threshold": threshold,
                "branching_factor": BRANCHING_FACTOR,
                "n_subclusters": n_subclusters,
                "n_clusters_found": None,
                "status": "too_few_subclusters",
                "silhouette": np.nan,
                "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan,
                "ari_vs_subtype_descriptive": np.nan,
                "cluster_sizes": "",
                "selected_for_k": False,
                "min_cluster_size": np.nan,
                "min_cluster_size_required": min_cluster_size_required,
            }
            rows.append(row)
            if n_subclusters < k:
                continue

            # With no new samples, partial_fit only groups the existing leaf centroids.
            tree.set_params(n_clusters=k).partial_fit()
            labels = tree.subcluster_labels_[subcluster_ids]
            sizes = pd.Series(labels).value_counts().sort_index()
            row["n_clusters_found"] = len(sizes)
            row["cluster_sizes"] = str({int(label): int(size) for label, size in sizes.items()})
            if len(sizes) != k:
                row["status"] = "too_few_clusters"
                continue

            row["min_cluster_size"] = int(sizes.min())
            if row["min_cluster_size"] < min_cluster_size_required:
                row["status"] = "cluster_too_small"
                continue

            metrics = evaluate_partition(matrix, labels, subtype, distances)
            row["ari_vs_subtype_descriptive"] = metrics.pop("ari_vs_pam50")
            row.update(status="ok", **metrics)
            # Prefer the tree with fewer subclusters when the silhouette scores tie.
            previous = selected.get(k)
            score = (row["silhouette"], -n_subclusters)
            if previous is None or score > (previous["silhouette"], -previous["n_subclusters"]):
                selected[k] = row

    for row in selected.values():
        row["selected_for_k"] = True
    return rows, selected


# ==================================================================================
# BOOTSTRAP: AGREEMENT BETWEEN RNA AND CNA
# ==================================================================================
# Resample the same patients in both modalities, holding assignments fixed.
def summarize_agreement(labels_rna, labels_cna, k):
    rng = np.random.default_rng(SEED)
    n_samples = len(labels_rna)
    values = np.empty(BOOTSTRAP_REPEATS)
    for repeat in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, n_samples, size=n_samples)
        values[repeat] = adjusted_rand_score(labels_rna[indices], labels_cna[indices])

    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "k": k,
        "n_samples": n_samples,
        "ari_rna_cna": adjusted_rand_score(labels_rna, labels_cna),
        "bootstrap_ari_mean": values.mean(),
        "bootstrap_ci_lower": low,
        "bootstrap_ci_upper": high,
    }


# ==================================================================================
# RNA-CNA CLUSTER MATCHING AND INDEPENDENCE
# ==================================================================================
def summarize_independence(counts):
    observed = counts.to_numpy()
    chi2, p_value, dof, expected = chi2_contingency(observed, correction=False)
    n_expected_lt_5 = np.count_nonzero(expected < 5)
    p_value_monte_carlo = np.nan

    # Use the same Pearson statistic under fixed margins when expected counts are small.
    if n_expected_lt_5:
        simulated = random_table.rvs(
            observed.sum(axis=1), observed.sum(axis=0),
            size=CHI2_RESAMPLES, random_state=np.random.default_rng(SEED),
        )
        simulated_chi2 = ((simulated - expected) ** 2 / expected).sum(axis=(1, 2))
        at_least_as_extreme = np.count_nonzero(simulated_chi2 >= chi2 - 1e-12)
        p_value_monte_carlo = (at_least_as_extreme + 1) / (CHI2_RESAMPLES + 1)

    return {
        "chi2": chi2,
        "dof": dof,
        "p_value": p_value,
        "cramers_v": np.sqrt(chi2 / (observed.sum() * (min(observed.shape) - 1))),
        "min_expected_count": expected.min(),
        "n_expected_lt_5": n_expected_lt_5,
        "p_value_monte_carlo": p_value_monte_carlo,
    }


def compare_clusters(labels, k):
    # Pair RNA and CNA by sample ID before computing the contingency table.
    paired = pd.concat(
        [
            labels["RNA"][f"k{k}"].rename("cluster_rna"),
            labels["CNA"][f"k{k}"].rename("cluster_cna"),
        ],
        axis=1,
    )
    if paired.isna().any().any():
        raise ValueError(f"RNA and CNA labels must cover the same samples for k={k}.")

    rna = paired["cluster_rna"]
    cna = paired["cluster_cna"]
    counts = pd.crosstab(rna, cna)

    # Match the CNA cluster IDs to RNA cluster IDs by maximum overlap.
    row_indices, column_indices = linear_sum_assignment(-counts.to_numpy())
    matching = dict(zip(counts.columns[column_indices], counts.index[row_indices]))
    paired["cluster_cna_matched"] = cna.map(matching)
    paired["discordant"] = rna.ne(paired["cluster_cna_matched"])
    discordants = paired.loc[
        paired["discordant"], ["cluster_rna", "cluster_cna_matched", "discordant"]
    ]

    summary = summarize_agreement(rna.to_numpy(), cna.to_numpy(), k)
    summary.update(summarize_independence(counts))
    summary.update(
        n_concordant=len(paired) - len(discordants),
        n_discordant=len(discordants),
        pct_discordant=100 * len(discordants) / len(paired),
    )

    # Keep the original CNA cluster IDs in the contingency table.
    return counts.iloc[:, column_indices], summary, discordants


# ==================================================================================
# SAVE CLUSTER METRICS AND RNA-CNA AGREEMENT
# ==================================================================================
def save_evaluation(matrices, labels, subtype):
    cluster_rows = []
    for modality in MODALITIES:
        for k in KS:
            cluster = labels[modality][f"k{k}"].reindex(subtype.index)
            sizes = cluster.value_counts().reindex(range(k), fill_value=0)
            cluster_rows.append({
                "modality": modality,
                "k": k,
                "cluster_sizes": " / ".join(map(str, sizes)),
                **evaluate_partition(matrices[modality], cluster.to_numpy(), subtype),
            })

    tables = {}
    agreement_rows = []
    discordant_samples = {}
    for k in KS:
        tables[k], summary, discordant_samples[k] = compare_clusters(labels, k)
        agreement_rows.append(summary)

    pd.DataFrame(cluster_rows).to_csv(OUT / "birch_cluster_metrics.csv", index=False)
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(OUT / "birch_rna_cna_agreement.csv", index=False)
    for k, discordants in discordant_samples.items():
        discordants.to_csv(OUT / f"discordant_birch_k{k}.csv", index_label="sample_id")

    return tables, agreement


# ==================================================================================
# MAIN: TRAINING PIPELINE
# ==================================================================================
def main():
    # ==================================================================================
    # DATA
    # ==================================================================================
    data = load_clustering_data()
    sample_ids = data["clinical"].index.rename("sample_id")
    if not sample_ids.is_unique or sample_ids.hasnans:
        raise ValueError("The cohort must have unique, non-missing sample IDs.")
    if len(sample_ids) <= max(KS):
        raise ValueError("Silhouette requires more samples than the requested number of clusters.")
    subtype = data["subtype"].reindex(sample_ids).astype("string")

    # ==================================================================================
    # CLUSTERING PER MODALITY
    # ==================================================================================
    results = []
    selected = {}
    matrices = {}
    for modality in MODALITIES:
        matrix = prepare_matrix(data[modality], modality)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{modality} contains NaN or infinite values after preprocessing.")
        matrices[modality] = matrix
        print(f"{modality}: {matrix.shape[0]} samples, {matrix.shape[1]} features", flush=True)
        rows, selected[modality] = evaluate_candidates(matrix, subtype, modality)
        results.extend(rows)

    # ==================================================================================
    # SAVE RESULTS AND MODELS
    # ==================================================================================
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "birch_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)
    missing = [f"{modality} k={k}" for modality in MODALITIES for k in KS if k not in selected[modality]]
    if missing:
        raise SystemExit(f"No valid BIRCH candidate for {', '.join(missing)}. See {results_path}.")

    MODELS.mkdir(parents=True, exist_ok=True)
    assignments = {}
    for modality in MODALITIES:
        labels = pd.DataFrame(index=sample_ids)
        for k, row in sorted(selected[modality].items()):
            # Refit the selected configuration so the saved estimator has its final labels.
            model = Birch(
                threshold=row["threshold"],
                branching_factor=BRANCHING_FACTOR,
                n_clusters=k,
            ).fit(matrices[modality])
            labels[f"k{k}"] = model.labels_
            joblib.dump(model, MODELS / f"birch_{modality}_k{k}.joblib", compress=1)
            print(
                f"{modality} k={k}: threshold={row['threshold']:.3f}, "
                f"silhouette={row['silhouette']:.3f}, cluster sizes={row['cluster_sizes']}",
                flush=True,
            )
        labels.to_csv(OUT / f"labels_birch_{modality}.csv")
        assignments[modality] = labels

    # ==================================================================================
    # CLUSTER METRICS AND AGREEMENT BETWEEN RNA AND CNA
    # ==================================================================================
    save_evaluation(matrices, assignments, subtype)
    print(f"Results saved in {OUT}\nModels saved in {MODELS}")


if __name__ == "__main__":
    main()
