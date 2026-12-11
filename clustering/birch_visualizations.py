"""
CLUSTERING - BIRCH VISUALIZATION

- Read the saved BIRCH results and assignments for RNA and CNA
- k = 2 and k = 3

Evaluation:
- Cluster sizes, Silhouette, Calinski-Harabasz, Davies-Bouldin and ARI with PAM50
- RNA-CNA agreement, Pearson chi-square, Cramer's V and discordant samples

Visualization:
- Silhouette and number of leaf subclusters across thresholds
- 2-component PCA of the same matrix used for clustering,
  coloured by PAM50 subtype and by BIRCH cluster
- PAM50 composition within each BIRCH cluster
- Contingency tables for RNA and CNA assignments
"""

import matplotlib

matplotlib.use("Agg")  # no window: it only writes image files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from Birch import KS, MODALITIES, OUT, ROOT, SEED, load_clustering_data, prepare_matrix, save_evaluation


# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
FIGS = ROOT / "results" / "figures" / "clustering"

SUBTYPE_COLORS = {
    "BRCA_Basal": "tab:red",
    "BRCA_Her2": "tab:green",
    "BRCA_LumA": "tab:blue",
    "BRCA_LumB": "tab:orange",
}
CLUSTER_COLORS = ("#4477AA", "#EE6677", "#228833")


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
    if not labels.index.is_unique or len(labels) != len(sample_ids) or not sample_ids.isin(labels.index).all():
        raise ValueError(f"{path.name} must contain one row per cohort sample.")

    # Use the cohort order for the PCA and the paired RNA/CNA comparison.
    labels = labels.reindex(sample_ids)
    for k in KS:
        column = f"k{k}"
        if column not in labels or set(labels[column]) != set(range(k)):
            raise ValueError(f"{path.name} must contain all cluster labels from 0 to {k - 1} in {column}.")
    return labels


# ==================================================================================
# FIGURE: SILHOUETTE AND LEAF SUBCLUSTERS BY THRESHOLD
# ==================================================================================
def plot_thresholds(results):
    fig, axes = plt.subplots(2, len(MODALITIES), figsize=(11, 6), sharex="col", layout="constrained")
    for col, modality in enumerate(MODALITIES):
        subset = results.loc[results["modality"] == modality].sort_values("threshold")
        score_ax, tree_ax = axes[:, col]

        for k in KS:
            candidates = subset.loc[subset["k"] == k]
            selected = candidates.loc[candidates["selected_for_k"]]
            line, = score_ax.plot(candidates["threshold"], candidates["silhouette"], "o-", label=f"k={k}")
            score_ax.scatter(
                selected["threshold"], selected["silhouette"],
                marker="D", s=65, color=line.get_color(), edgecolors="black", zorder=3,
            )

        # A cross at the bottom marks a threshold without a valid clustering for either k.
        by_threshold = subset.groupby("threshold", sort=True)
        invalid = by_threshold["silhouette"].count().eq(0)
        if invalid.any():
            score_ax.scatter(
                invalid.index[invalid], np.full(invalid.sum(), 0.06),
                transform=score_ax.get_xaxis_transform(), marker="x", color="0.35", label="No valid fit",
            )

        # The same tree supplies leaf subclusters to both values of k.
        n_subclusters = by_threshold["n_subclusters"].first()
        tree_ax.plot(n_subclusters.index, n_subclusters, "o-", color="0.35")
        tree_ax.set_xticks(n_subclusters.index, [f"{value:.1f}" for value in n_subclusters.index])
        tree_ax.set(xlabel="Threshold", ylabel="Leaf subclusters")
        score_ax.set(title=modality, ylabel="Silhouette")
        score_ax.legend()

    fig.suptitle("BIRCH threshold comparison\nDiamonds mark the selected fits")
    save_figure(fig, "birch_threshold_comparison.png")


# ==================================================================================
# FIGURE: rows = modality | columns = subtype, k=2, k=3 (same PCA projection)
# ==================================================================================
def scatter_groups(ax, xy, groups, colors, title):
    for group, color in colors.items():
        mask = groups.eq(group).to_numpy(dtype=bool)
        count = mask.sum()
        name = f"Cluster {group}" if isinstance(group, int) else group.removeprefix("BRCA_")
        ax.scatter(
            xy[mask, 0], xy[mask, 1], s=15, alpha=0.7, color=color,
            label=f"{name} (n={count})", zorder=3 if count == 1 else 2,
        )
    ax.set_title(title)
    ax.legend(fontsize=8, markerscale=1.3)


def plot_pca(matrices, labels, subtype, subtype_colors):
    fig, axes = plt.subplots(
        len(MODALITIES), 1 + len(KS), figsize=(15, 8),
        sharex="row", sharey="row", layout="constrained",
    )
    for row, modality in enumerate(MODALITIES):
        # 2-component PCA of the same matrix, only to visualise.
        pca = PCA(n_components=2, random_state=SEED)
        xy = pca.fit_transform(matrices[modality])
        pc1, pc2 = pca.explained_variance_ratio_

        scatter_groups(axes[row, 0], xy, subtype, subtype_colors, f"{modality}: PAM50 subtype")
        for col, k in enumerate(KS, start=1):
            colors = {cluster: CLUSTER_COLORS[cluster] for cluster in range(k)}
            scatter_groups(axes[row, col], xy, labels[modality][f"k{k}"], colors, f"{modality}: BIRCH k={k}")

        for ax in axes[row]:
            ax.set_xlabel(f"PC1 ({pc1:.1%})")
        axes[row, 0].set_ylabel(f"PC2 ({pc2:.1%})")

    fig.suptitle("PCA of all variables, coloured by PAM50 subtype and BIRCH cluster")
    save_figure(fig, "birch_pca_overview.png")


# ==================================================================================
# FIGURE: PAM50 COMPOSITION WITHIN EACH CLUSTER
# ==================================================================================
def plot_pam50_composition(labels, subtype, subtype_colors):
    fig, axes = plt.subplots(len(MODALITIES), len(KS), figsize=(10, 7), sharey=True)
    for row, modality in enumerate(MODALITIES):
        for col, k in enumerate(KS):
            ax = axes[row, col]
            counts = pd.crosstab(labels[modality][f"k{k}"], subtype).reindex(
                index=range(k), columns=list(subtype_colors), fill_value=0,
            )
            totals = counts.sum(axis=1)
            # Show percentages within each cluster and the sample count above each bar.
            percentages = counts.div(totals, axis=0) * 100
            percentages.rename(columns=lambda name: name.removeprefix("BRCA_")).plot.bar(
                ax=ax, stacked=True, color=list(subtype_colors.values()), legend=False, rot=0,
            )
            for cluster, total in totals.items():
                ax.text(cluster, 102, f"n={total}", ha="center", va="bottom", fontsize=9)
            ax.set(title=f"{modality}: k={k}", xlabel="BIRCH cluster", ylabel="Samples (%)", ylim=(0, 112))

    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle("PAM50 subtype composition within BIRCH clusters")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    save_figure(fig, "birch_pam50_composition.png")


# ==================================================================================
# FIGURE: AGREEMENT BETWEEN RNA AND CNA CLUSTERINGS
# ==================================================================================
def plot_agreement(tables, agreement):
    summary = agreement.set_index("k")
    vmax = max(table.to_numpy().max() for table in tables.values())
    fig, axes = plt.subplots(1, len(KS), figsize=(10, 4.5), layout="constrained")
    for k, ax in zip(KS, axes):
        table = tables[k]
        row = summary.loc[k]
        image = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), count in np.ndenumerate(table.to_numpy()):
            color = "white" if count > 0.6 * vmax else "black"
            ax.text(j, i, str(count), ha="center", va="center", color=color)
        ax.set_xticks(range(k), table.columns)
        ax.set_yticks(range(k), table.index)
        ax.set(xlabel="CNA cluster (matched order)", ylabel="RNA cluster")
        # Use the fixed-margin p-value for sparse contingency tables.
        p_label = f"p = {row['p_value']:.3g}"
        if pd.notna(row["p_value_monte_carlo"]):
            p_label = f"p (Monte Carlo) = {row['p_value_monte_carlo']:.3g}"
        ax.set_title(
            f"k={k} | ARI {row['ari_rna_cna']:.3f}, 95% CI "
            f"[{row['bootstrap_ci_lower']:.3f}, {row['bootstrap_ci_upper']:.3f}]\n"
            f"χ²({int(row['dof'])}) = {row['chi2']:.2f} | V = {row['cramers_v']:.3f} | {p_label}",
            fontsize=10,
        )

    fig.colorbar(image, ax=axes, label="Samples", shrink=0.8)
    fig.suptitle("Agreement between RNA and CNA BIRCH clusters")
    save_figure(fig, "birch_rna_cna_agreement.png")


# ==================================================================================
# MAIN: LOAD TRAINING OUTPUT AND GENERATE METRICS AND FIGURES
# ==================================================================================
def main():
    results_path = OUT / "birch_results.csv"
    label_paths = {modality: OUT / f"labels_birch_{modality}.csv" for modality in MODALITIES}
    missing = [path.name for path in (results_path, *label_paths.values()) if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing BIRCH training output ({', '.join(missing)}). Run clustering/Birch.py first.")

    data = load_clustering_data()
    sample_ids = data["clinical"].index.rename("sample_id")
    subtype = data["subtype"].reindex(sample_ids).astype("string")
    plot_subtype = subtype.fillna("Unknown")
    subtype_colors = {name: SUBTYPE_COLORS.get(name, "0.55") for name in sorted(plot_subtype.unique())}
    labels = {modality: load_labels(path, sample_ids) for modality, path in label_paths.items()}
    FIGS.mkdir(parents=True, exist_ok=True)

    matrices = {modality: prepare_matrix(data[modality], modality) for modality in MODALITIES}
    tables, agreement = save_evaluation(matrices, labels, subtype)

    plot_thresholds(pd.read_csv(results_path))
    plot_pca(matrices, labels, plot_subtype, subtype_colors)
    plot_pam50_composition(labels, plot_subtype, subtype_colors)
    plot_agreement(tables, agreement)
    print(f"Cluster metrics and agreement saved in {OUT}\nFigures saved in {FIGS}")


if __name__ == "__main__":
    main()
