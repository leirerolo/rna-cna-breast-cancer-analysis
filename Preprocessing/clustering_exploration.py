"""
EXPLORATION (clustering): 3-component PCA of RNA (log2(x+1)) and CNA (log2),
coloured by PAM50 subtype. Nothing is trained.

- PCA is unsupervised and is computed on the 945 patients.
- The subtype is used ONLY to colour the points, never as input.
- Representation: the N_GENES most variable genes, standardised, then PCA.

Outputs: results/figures/pca_rna_cna_3d.png   (static 3-D projection, 3 viewing angles)
         results/figures/pca_3d_RNA.html      (interactive, only if plotly is installed)
         results/figures/pca_3d_CNA.html      (interactive, only if plotly is installed)
         results/figures/pca_variance.png     (cumulative explained variance)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # no window: it only writes image files
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


N_GENES = 2000     # most variable genes kept (arbitrary: try 500, 2000 and all)
N_COMPONENTS = 20  # computed so the variance curve can be drawn; only PC1-PC3 are plotted
SEED = 42

# (elevation, azimuth) of each column of the static figure
VIEWS = [(20, -60), (20, 30), (60, 120)]


COLORS = {
    "BRCA_Basal": "tab:red",
    "BRCA_Her2": "tab:green",
    "BRCA_LumA": "tab:blue",
    "BRCA_LumB": "tab:orange",
}


# ==================================================================================
# DATA
# ==================================================================================
clinical = pd.read_csv(P / "clinical_945.csv", usecols=["SAMPLE_ID", "SUBTYPE"],
                       index_col="SAMPLE_ID")
data = {
    "RNA": pd.read_parquet(P / "rna_log2.parquet"),
    "CNA": pd.read_parquet(P / "cna_log2_raw.parquet"),
}


for name, df in data.items():
    assert df.index.equals(clinical.index), f"{name}: samples differ from clinical table"
    assert not df.isna().any().any(), f"{name} has NaN values"
assert set(clinical["SUBTYPE"]) == set(COLORS), "Unexpected subtype names"


# ==================================================================================
# PCA
# ==================================================================================
def run_pca(df):
    """Most variable genes -> standardisation -> PCA. Returns scores and variance ratios."""
    top = df.var().nlargest(N_GENES).index
    X = StandardScaler().fit_transform(df[top])
    pca = PCA(n_components=N_COMPONENTS, random_state=SEED)
    return pca.fit_transform(X), pca.explained_variance_ratio_


results = {name: run_pca(df) for name, df in data.items()}


# ==================================================================================
# FIGURE 1: PC1 vs PC2 vs PC3 (static, one row per omic, one column per view)
# ==================================================================================
fig = plt.figure(figsize=(18, 11))
for row, (name, (scores, ratio)) in enumerate(results.items()):
    for col, (elev, azim) in enumerate(VIEWS):
        ax = fig.add_subplot(len(results), len(VIEWS),
                             row * len(VIEWS) + col + 1, projection="3d")
        for subtype, color in COLORS.items():
            mask = (clinical["SUBTYPE"] == subtype).to_numpy()
            ax.scatter(scores[mask, 0], scores[mask, 1], scores[mask, 2],
                       s=14, alpha=0.7, c=color,
                       label=f"{subtype.replace('BRCA_', '')} (n={mask.sum()})")
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
        ax.set_zlabel(f"PC3 ({ratio[2]:.1%})")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"{name} (top {N_GENES} genes) - elev={elev}, azim={azim}", fontsize=10)
        if row == 0 and col == 0:
            ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "pca_rna_cna_3d.png", dpi=200)
plt.close(fig)


# ==================================================================================
# FIGURE 2: interactive HTML (rotate with the mouse) - needs `pip install plotly`
# ==================================================================================
try:
    import plotly.graph_objects as go

    for name, (scores, ratio) in results.items():
        fig3d = go.Figure()
        for subtype, color in COLORS.items():
            mask = (clinical["SUBTYPE"] == subtype).to_numpy()
            fig3d.add_trace(go.Scatter3d(
                x=scores[mask, 0], y=scores[mask, 1], z=scores[mask, 2],
                mode="markers", name=subtype.replace("BRCA_", ""),
                marker=dict(size=3, opacity=0.75, color=color.replace("tab:", "")),
                text=clinical.index[mask],
                hovertemplate="%{text}<br>PC1=%{x:.1f}<br>PC2=%{y:.1f}<br>PC3=%{z:.1f}<extra></extra>",
            ))
        fig3d.update_layout(
            title=f"PCA 3D - {name} (top {N_GENES} variable genes)",
            scene=dict(xaxis_title=f"PC1 ({ratio[0]:.1%})",
                       yaxis_title=f"PC2 ({ratio[1]:.1%})",
                       zaxis_title=f"PC3 ({ratio[2]:.1%})"),
            margin=dict(l=0, r=0, b=0, t=40),
        )
        fig3d.write_html(FIGS / f"pca_3d_{name}.html")
    print("Interactive HTML saved.")
except ImportError:
    print("plotly not installed -> skipping interactive HTML (pip install plotly)")


# ==================================================================================
# FIGURE 3: cumulative explained variance (useful to choose the number of components)
# ==================================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name, (_, ratio) in results.items():
    ax.plot(range(1, N_COMPONENTS + 1), ratio.cumsum(), marker="o", ms=3, label=name)
ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title("PCA - cumulative explained variance")
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "pca_variance.png", dpi=200)
plt.close(fig)


for name, (_, ratio) in results.items():
    print(f"{name}: PC1 {ratio[0]:.1%} | PC2 {ratio[1]:.1%} | PC3 {ratio[2]:.1%} | "
          f"first {N_COMPONENTS} components {ratio.sum():.1%}")
print(f"Figures saved in {FIGS}")
