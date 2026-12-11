"""
CLUSTERING - GAUSSIAN MIXTURE VISUALIZATION

- Reads the BIC results and saved GMM labels for RNA and CNA
- k = 2 and k = 3

Evaluation:
- BIC for diagonal and spherical covariance
- Silhouette, Calinski-Harabasz, Davies-Bouldin and cluster sizes
- ARI with PAM50 subtype (descriptive only)
- Agreement between RNA and CNA (ARI + paired bootstrap interval)
- Chi-square test, Cramer's V and discordant tumors after cluster matching

Visualization:
- 2-component PCA of the same matrix used for clustering,
  coloured by PAM50 subtype and by GMM cluster
- PAM50 composition within each GMM cluster
- Contingency tables for RNA and CNA assignments
"""

import matplotlib

matplotlib.use("Agg")   # no window: it only writes image files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from Gaussian_mixture import (
    COMPONENT_COUNTS,
    COVARIANCE_TYPES,
    MODALITIES,
    OUT,
    ROOT,
    SEED,
    load_clustering_data,
    prepare_matrix,
)


# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
FIGS = ROOT / "results" / "figures" / "clustering"
BOOTSTRAP_REPEATS = 1000
SUBTYPE_COLORS = {
    "BRCA_Basal": "tab:red",
    "BRCA_Her2": "tab:green",
    "BRCA_LumA": "tab:blue",
    "BRCA_LumB": "tab:orange",
}
CLUSTER_COLORS = {0: "#4477AA", 1: "#EE6677", 2: "#228833"}


# ==================================================================================
# FIGURE OUTPUT
# ==================================================================================
def save_figure(fig, filename):
    fig.savefig(FIGS / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==================================================================================
# DATA: SAVED CLUSTER LABELS
# ==================================================================================
def load_labels(path, sample_ids):
    labels = pd.read_csv(path, index_col="sample_id")
    if not labels.index.is_unique or len(labels) != len(sample_ids):
        raise ValueError(f"{path.name} must contain one row per cohort sample.")
    if not sample_ids.isin(labels.index).all():
        raise ValueError(f"{path.name} does not match the preprocessed cohort.")

    # Use the cohort order for the PCA points and the paired RNA/CNA comparison.
    labels = labels.reindex(sample_ids)
    for k in COMPONENT_COUNTS:
        column = f"k{k}"
        if column not in labels or not labels[column].isin(range(k)).all():
            raise ValueError(f"{path.name} must contain valid cluster labels in {column}.")
    return labels


# ==================================================================================
# FIGURE: BIC BY MODALITY AND COVARIANCE TYPE
# ==================================================================================
def plot_bic(results):
    fig, axes = plt.subplots(1, len(MODALITIES), figsize=(10, 4), layout="constrained")
    positions = np.arange(len(COMPONENT_COUNTS))
    width = 0.34

    for ax, modality in zip(axes, MODALITIES):
        subset = results.loc[results["modality"] == modality]
        for j, covariance in enumerate(COVARIANCE_TYPES):
            candidates = subset.loc[subset["covariance_type"] == covariance]
            candidates = candidates.set_index("k").loc[list(COMPONENT_COUNTS)]
            x = positions + (j - 0.5) * width
            bars = ax.bar(x, candidates["bic"], width=width, label=covariance)
            # Hatching marks failed convergence. Diamonds mark the selected fits.
            for bar, converged in zip(bars, candidates["converged"]):
                if not converged:
                    bar.set_hatch("//")
            selected = candidates["selected_for_k"].to_numpy(dtype=bool)
            ax.scatter(x[selected], candidates.loc[selected, "bic"], color="black", marker="D", s=18)

        ax.set_title(modality)
        ax.set_xticks(positions, [f"k = {k}" for k in COMPONENT_COUNTS])
        ax.set_ylabel("BIC (lower is better)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.legend()

    fig.suptitle("GMM covariance comparison\nDiamonds mark the selected fit for each k")
    save_figure(fig, "gmm_bic_comparison.png")


# ==================================================================================
# CLUSTER EVALUATION PER MODALITY
# ==================================================================================
def evaluate_clusters(data, labels, subtype):
    rows = []
    projections = {}
    known_subtype = subtype.notna()
    for modality in MODALITIES:
        matrix = prepare_matrix(data[modality], modality)
        for k in COMPONENT_COUNTS:
            cluster = labels[modality][f"k{k}"]
            sizes = cluster.value_counts().reindex(range(k), fill_value=0)
            row = {
                "modality": modality,
                "k": k,
                "cluster_sizes": " / ".join(map(str, sizes)),
                "silhouette": np.nan,
                "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan,
                "ari_vs_pam50": np.nan,
            }

            # Internal scores require at least two occupied clusters and fewer clusters than samples.
            if 1 < cluster.nunique() < len(cluster):
                row.update(
                    silhouette=silhouette_score(matrix, cluster),
                    calinski_harabasz=calinski_harabasz_score(matrix, cluster),
                    davies_bouldin=davies_bouldin_score(matrix, cluster),
                )
            if known_subtype.sum() >= 2:
                row["ari_vs_pam50"] = adjusted_rand_score(
                    subtype[known_subtype], cluster[known_subtype],
                )
            rows.append(row)

        # The projection is used only for the figure.
        pca = PCA(n_components=2, random_state=SEED)
        xy = pca.fit_transform(matrix)
        projections[modality] = (xy, pca.explained_variance_ratio_)
    return pd.DataFrame(rows), projections


# ==================================================================================
# FIGURE: rows = modality | columns = subtype | k=2 | k=3 (same PCA projection)
# ==================================================================================
def scatter_groups(ax, xy, groups, colors, title):
    for name, color in colors.items():
        mask = groups.eq(name).to_numpy(dtype=bool)
        label = str(name).removeprefix("BRCA_")
        ax.scatter(
            xy[mask, 0], xy[mask, 1], s=15, alpha=0.65, color=color, linewidths=0,
            label=f"{label} (n={mask.sum()})",
        )
    ax.set_title(title)
    ax.legend(fontsize=8, markerscale=1.3)


def plot_pca(projections, labels, subtype, subtype_colors):
    fig, axes = plt.subplots(
        len(MODALITIES), 1 + len(COMPONENT_COUNTS),
        figsize=(15, 8), sharex="row", sharey="row", layout="constrained",
    )
    for row, modality in enumerate(MODALITIES):
        xy, (pc1, pc2) = projections[modality]

        scatter_groups(axes[row, 0], xy, subtype, subtype_colors, f"{modality} · PAM50")
        for col, k in enumerate(COMPONENT_COUNTS, start=1):
            colors = {cluster: CLUSTER_COLORS[cluster] for cluster in range(k)}
            scatter_groups(axes[row, col], xy, labels[modality][f"k{k}"], colors, f"{modality} · GMM k={k}")

        for ax in axes[row]:
            ax.set_xlabel(f"PC1 ({pc1:.1%})")
            ax.tick_params(axis="x", labelbottom=True)
        axes[row, 0].set_ylabel(f"PC2 ({pc2:.1%})")

    fig.suptitle("PCA of all variables · same projection across each row")
    save_figure(fig, "gmm_pca_overview.png")


# ==================================================================================
# FIGURE: PAM50 COMPOSITION WITHIN EACH CLUSTER
# ==================================================================================
def plot_pam50_composition(labels, subtype, subtype_colors):
    fig, axes = plt.subplots(len(MODALITIES), len(COMPONENT_COUNTS), figsize=(9, 7))
    for row, modality in enumerate(MODALITIES):
        for col, k in enumerate(COMPONENT_COUNTS):
            ax = axes[row, col]
            counts = pd.crosstab(labels[modality][f"k{k}"], subtype).reindex(
                index=range(k), columns=list(subtype_colors), fill_value=0,
            )
            totals = counts.sum(axis=1)
            # Percentages are calculated within each cluster. The sample count gives the denominator.
            percent = counts.div(totals.replace(0, np.nan), axis=0).fillna(0) * 100
            percent.rename(columns=lambda name: name.removeprefix("BRCA_")).plot.bar(
                ax=ax, stacked=True, color=list(subtype_colors.values()), legend=False, rot=0,
            )
            for cluster, total in totals.items():
                ax.text(cluster, 102, f"n={total}", ha="center", va="bottom", fontsize=9)
            ax.set(title=f"{modality} · k={k}", xlabel="GMM cluster", ylabel="Patients (%)", ylim=(0, 112))

    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle("PAM50 subtype composition within GMM clusters")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save_figure(fig, "gmm_pam50_composition.png")


# ==================================================================================
# BOOTSTRAP: AGREEMENT BETWEEN RNA AND CNA
# ==================================================================================
# Paired bootstrap over patients with the cluster labels kept fixed.
# The interval captures sampling uncertainty in the ARI.
def summarize_agreement(rna, cna, k):
    rng = np.random.default_rng(SEED)
    n = len(rna)
    values = np.empty(BOOTSTRAP_REPEATS)
    for repeat in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, n, size=n)
        values[repeat] = adjusted_rand_score(rna[indices], cna[indices])

    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "k": k,
        "n_samples": n,
        "ari_rna_cna": adjusted_rand_score(rna, cna),
        "bootstrap_ari_mean": values.mean(),
        "bootstrap_ci_lower": low,
        "bootstrap_ci_upper": high,
    }


# ==================================================================================
# RNA-CNA CLUSTER MATCHING AND INDEPENDENCE
# ==================================================================================
def match_clusters(counts):
    # Map original CNA cluster IDs to RNA cluster IDs by maximum overlap.
    row_indices, column_indices = linear_sum_assignment(-counts.to_numpy())
    return dict(zip(counts.columns[column_indices], counts.index[row_indices]))


def summarize_independence(counts):
    # Exclude empty margins from the chi-square calculation.
    occupied = counts.loc[counts.sum(axis=1).gt(0), counts.sum(axis=0).gt(0)]
    min_dimension = min(occupied.shape)
    if min_dimension < 2:
        return {"chi2": np.nan, "dof": 0, "p_value": np.nan, "cramers_v": np.nan}

    chi2, p_value, dof, _ = chi2_contingency(occupied, correction=False)
    n = occupied.to_numpy().sum()
    return {
        "chi2": chi2,
        "dof": dof,
        "p_value": p_value,
        "cramers_v": np.sqrt(chi2 / (n * (min_dimension - 1))),
    }


def compare_clusters(labels, k):
    # Pair modalities by sample ID before comparing their assignments.
    assignments = pd.concat(
        [
            labels["RNA"][f"k{k}"].rename("cluster_rna"),
            labels["CNA"][f"k{k}"].rename("cluster_cna"),
        ],
        axis=1,
    )
    rna = assignments["cluster_rna"]
    cna = assignments["cluster_cna"]
    counts = pd.crosstab(rna, cna).reindex(index=range(k), columns=range(k), fill_value=0)
    matching = match_clusters(counts)

    assignments["cluster_cna_matched"] = cna.map(matching)
    assignments["discordant"] = rna.ne(assignments["cluster_cna_matched"])
    discordants = assignments.loc[
        assignments["discordant"], ["cluster_rna", "cluster_cna_matched", "discordant"]
    ]

    summary = summarize_agreement(rna.to_numpy(), cna.to_numpy(), k)
    summary.update(summarize_independence(counts))
    summary.update(
        n_concordant=len(assignments) - len(discordants),
        n_discordant=len(discordants),
        pct_discordant=100 * len(discordants) / len(assignments),
    )
    # Display the original CNA cluster IDs in the matched order.
    return counts.loc[:, sorted(matching, key=matching.get)], summary, discordants


# ==================================================================================
# FIGURE: AGREEMENT BETWEEN RNA AND CNA CLUSTERINGS
# ==================================================================================
def plot_agreement(labels):
    tables = []
    summary = []
    for k in COMPONENT_COUNTS:
        table, row, discordants = compare_clusters(labels, k)
        tables.append(table)
        summary.append(row)
        discordants.to_csv(OUT / f"discordant_gmm_k{k}.csv", index_label="sample_id")

    vmax = max(table.to_numpy().max() for table in tables)
    fig, axes = plt.subplots(1, len(tables), figsize=(10, 4), layout="constrained")
    for ax, table, row in zip(axes, tables, summary):
        image = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), count in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, str(count), ha="center", va="center", color="white" if count > 0.6 * vmax else "black")
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_yticks(range(len(table.index)), table.index)
        ax.set(xlabel="CNA cluster (matched order)", ylabel="RNA cluster")
        ax.set_title(
            f"k={row['k']} · ARI {row['ari_rna_cna']:.3f}\n"
            f"95% bootstrap CI [{row['bootstrap_ci_lower']:.3f}, {row['bootstrap_ci_upper']:.3f}]"
        )
    fig.colorbar(image, ax=axes, label="Patients", shrink=0.8)
    fig.suptitle("Agreement between RNA and CNA GMM clusters")
    save_figure(fig, "gmm_rna_cna_agreement.png")
    pd.DataFrame(summary).to_csv(OUT / "gmm_rna_cna_agreement.csv", index=False)


# ==================================================================================
# LOAD TRAINING OUTPUT AND GENERATE METRICS AND FIGURES
# ==================================================================================
def main():
    bic_path = OUT / "gmm_results.csv"
    label_paths = {modality: OUT / f"labels_gmm_{modality}.csv" for modality in MODALITIES}
    missing = [path for path in (bic_path, *label_paths.values()) if not path.is_file()]
    if missing:
        files = ", ".join(path.name for path in missing)
        raise SystemExit(f"Missing GMM training output ({files}). Run {ROOT / 'clustering' / 'Gaussian_mixture.py'} first.")

    data = load_clustering_data()
    sample_ids = data["clinical"].index.rename("sample_id")
    labels = {modality: load_labels(path, sample_ids) for modality, path in label_paths.items()}
    subtype = data["subtype"].reindex(sample_ids).astype("string")
    plot_subtype = subtype.fillna("Unknown")
    subtype_colors = {name: SUBTYPE_COLORS.get(name, "0.55") for name in sorted(plot_subtype.unique())}
    FIGS.mkdir(parents=True, exist_ok=True)

    metrics, projections = evaluate_clusters(data, labels, subtype)
    metrics_path = OUT / "gmm_cluster_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    plot_bic(pd.read_csv(bic_path))
    plot_pca(projections, labels, plot_subtype, subtype_colors)
    plot_pam50_composition(labels, plot_subtype, subtype_colors)
    plot_agreement(labels)
    print(f"Cluster metrics saved in {metrics_path}")
    print(f"Figures saved in {FIGS}\nAgreement summary saved in {OUT / 'gmm_rna_cna_agreement.csv'}")


if __name__ == "__main__":
    main()
