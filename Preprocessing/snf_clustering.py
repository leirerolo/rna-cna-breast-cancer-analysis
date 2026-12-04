"""
CLUSTERING EXTRA: 
- Similarity Network Fusion (SNF), clustering of the RNA, CNA
and fused networks, comparison of the assignments and definition of discordant tumours

- Input: all variables; RNA standardised, CNA centred, 945 patients
- One patient-similarity network per modality (squared Euclidean distance ->
  scaled exponential kernel; K = 20 neighbours, mu = 0.5) and the fused network (SNF)

- PRIMARY clustering: spectral clustering on each network (RNA, CNA, fused) with k = 2
- SENSITIVITY: k = 3; agglomerative hierarchical clustering with average linkage
  on a distance derived from each network; K = 10 and 30
- DISCORDANT tumour: its CNA cluster does not correspond to its RNA cluster after the
  optimal one-to-one matching of the clusters (Hungarian algorithm)
  Each discordant tumour is also labelled by which modality the fused network follows
- Permutation test: shows if RNA and CNA clusterings agree more than by chance

"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn.utils
import snf
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix


def _check_array_compat(array, **kwargs):
    if "force_all_finite" in kwargs:
        value = kwargs.pop("force_all_finite")
        try:
            return sklearn.utils.check_array(array, ensure_all_finite=value, **kwargs)
        except TypeError:
            return sklearn.utils.check_array(array, force_all_finite=value, **kwargs)
    return sklearn.utils.check_array(array, **kwargs)


snf.compute.check_array = _check_array_compat

OUT = ROOT / "results" / "clustering"
FIGS = ROOT / "results" / "figures" / "clustering"
P = ROOT / "data" / "processed"
for folder in (OUT, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = (2, 3)
K_NEIGHBORS = 20 #primary number of neighbours
K_SENSITIVITY = (10, 30) #sensitivity analysis
MU = 0.5
T_ITERATIONS = 20
MIN_CLUSTER_FRACTION = 0.05 #warn if a cluster has fewer patients than this fraction
N_PERMUTATIONS = 1000
N_BOOTSTRAP = 1000
METHODS = ("spectral", "hierarchical")


# ==================================================================================
# HELPERS
# ==================================================================================
def symmetrize(W):
    return (W + W.T) / 2


def spectral_labels(W, k):
    model = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="kmeans",
                               n_init=20, random_state=SEED)
    return model.fit_predict(W)


def hierarchical_labels(W, k):
    #average-linkage agglomerative clustering on a distance derived from the similarity network
    n = W.shape[0]
    off_diagonal_max = W[~np.eye(n, dtype=bool)].max()
    D = np.clip(1 - W / off_diagonal_max, 0, None)
    np.fill_diagonal(D, 0)
    return AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                   linkage="average").fit_predict(D)


def cluster_labels(method, W, k):
    return spectral_labels(W, k) if method == "spectral" else hierarchical_labels(W, k)


def match_to_reference(reference, other, k):
    #relabel 'other' so its clusters correspond optimally (one-to-one) to those of 'reference'
    table = np.zeros((k, k), dtype=int)
    np.add.at(table, (reference, other), 1)
    rows, cols = linear_sum_assignment(-table)
    mapping = dict(zip(cols, rows))
    return np.array([mapping[c] for c in other])


def discordant_fraction(rna, cna, k):
    return float((match_to_reference(rna, cna, k) != rna).mean())


def bootstrap_ari(a, b, rng, repeats=N_BOOTSTRAP):
    #95% interval of the ARI resampling patients (labels held fixed, no refitting)
    n = len(a)
    values = [adjusted_rand_score(a[i], b[i]) for i in (rng.choice(n, n) for _ in range(repeats))]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def categorise(rna, cna_matched, fused_matched):
    return np.where(rna == cna_matched, "concordant",
           np.where(fused_matched == rna, "discordant_fused_follows_RNA",
           np.where(fused_matched == cna_matched, "discordant_fused_follows_CNA",
                    "discordant_fused_neither")))


def check_sizes(name, labels):
    sizes = pd.Series(labels).value_counts().sort_index()
    flag = "  <-- WARNING: very small cluster" if sizes.min() < MIN_CLUSTER_FRACTION * len(labels) else ""
    print(f"   {name}: sizes {sizes.to_dict()}{flag}")


# ==================================================================================
# DATA, DISTANCES AND NETWORKS
# ==================================================================================
t0 = time.time()
data = load_clustering_data()
sample_ids = data["subtype"].index
matrices = {m: prepare_matrix(data[m], m) for m in ("RNA", "CNA")}
print(f"Data loaded: {len(sample_ids)} patients | RNA {matrices['RNA'].shape[1]} variables, "
      f"CNA {matrices['CNA'].shape[1]} variables  [{time.time() - t0:.0f}s]", flush=True)

#squared Euclidean distances between patients (computed once, reused for every K)
distances = {m: squareform(pdist(X, metric="sqeuclidean")) for m, X in matrices.items()}
print(f"Distances computed  [{time.time() - t0:.0f}s]", flush=True)

networks = {}   #K -> {"RNA": W, "CNA": W, "fused": W}
for K in (K_NEIGHBORS,) + K_SENSITIVITY:
    affinity = {m: snf.compute.affinity_matrix(distances[m], K=K, mu=MU) for m in distances}
    fused = snf.snf(affinity["RNA"], affinity["CNA"], K=K, t=T_ITERATIONS)
    networks[K] = {"RNA": symmetrize(affinity["RNA"]), "CNA": symmetrize(affinity["CNA"]),
                   "fused": symmetrize(fused)}
    print(f"SNF with K = {K} done  [{time.time() - t0:.0f}s]", flush=True)

np.save(P / f"snf_fused_K{K_NEIGHBORS}.npy", networks[K_NEIGHBORS]["fused"])
print("Eigengap suggestion for the number of clusters in the fused network "
      "(best, second best):", snf.get_n_clusters(networks[K_NEIGHBORS]["fused"], range(2, 6)))

# ==================================================================================
# CLUSTERING OF THE THREE NETWORKS (primary K)
# ==================================================================================
primary = networks[K_NEIGHBORS]
labels = {}   # (method, source, k) -> array
for method in METHODS:
    for source in ("RNA", "CNA", "fused"):
        for k in KS:
            labels[(method, source, k)] = cluster_labels(method, primary[source], k)

    print(f"\n--- {method}: cluster sizes ---")
    for source in ("RNA", "CNA", "fused"):
        for k in KS:
            check_sizes(f"{source}, k = {k}", labels[(method, source, k)])

    for source in ("RNA", "CNA", "fused"):
        pd.DataFrame({f"k{k}": labels[(method, source, k)] for k in KS}, index=sample_ids) \
            .rename_axis("sample_id").to_csv(OUT / f"labels_{method}_{source}.csv")

# ==================================================================================
# AGREEMENT BETWEEN RNA, CNA AND FUSED CLUSTERINGS
# ==================================================================================
rng = np.random.default_rng(SEED)
agreement_rows = []
print(f"\n{'=' * 80}\nAGREEMENT (cluster numbers are arbitrary: ARI and optimal matching)")

for method in METHODS:
    for k in KS:
        rna, cna, fused = (labels[(method, s, k)] for s in ("RNA", "CNA", "fused"))
        observed = discordant_fraction(rna, cna, k)
        null = np.array([discordant_fraction(rna, rng.permutation(cna), k)
                         for _ in range(N_PERMUTATIONS)])
        p_chance = (1 + int((null <= observed).sum())) / (1 + N_PERMUTATIONS)
        low, high = bootstrap_ari(rna, cna, rng)

        row = {
            "method": method, "k": k,
            "ari_rna_cna": adjusted_rand_score(rna, cna),
            "ari_rna_cna_ci_lower": low, "ari_rna_cna_ci_upper": high,
            "ari_fused_rna": adjusted_rand_score(fused, rna),
            "ari_fused_cna": adjusted_rand_score(fused, cna),
            "discordant_fraction": observed,
            "discordant_fraction_chance_mean": float(null.mean()),
            "p_agreement_better_than_chance": p_chance,
        }
        agreement_rows.append(row)

        print(f"\n{method}, k = {k}: ARI(RNA, CNA) = {row['ari_rna_cna']:.3f} "
              f"(bootstrap 95% CI {low:.3f} to {high:.3f}) | "
              f"ARI(fused, RNA) = {row['ari_fused_rna']:.3f} | ARI(fused, CNA) = {row['ari_fused_cna']:.3f}")
        print(f"   discordant fraction: {observed:.1%} (expected by chance: {null.mean():.1%}; "
              f"permutation p = {p_chance:.3f})")
        print(pd.crosstab(pd.Series(rna, name="RNA cluster"), pd.Series(cna, name="CNA cluster")))

# ==================================================================================
# SENSITIVITY TO THE NUMBER OF NEIGHBOURS K
# ==================================================================================
print(f"\n{'=' * 80}\nSENSITIVITY TO K (spectral clustering)")
for K in K_SENSITIVITY:
    for k in KS:
        rna_k, cna_k, fused_k = (spectral_labels(networks[K][s], k) for s in ("RNA", "CNA", "fused"))
        agreement_rows.append({
            "method": f"spectral_K{K}", "k": k,
            "ari_rna_cna": adjusted_rand_score(rna_k, cna_k),
            "ari_fused_vs_primary_fused": adjusted_rand_score(fused_k, labels[("spectral", "fused", k)]),
            "discordant_fraction": discordant_fraction(rna_k, cna_k, k),
        })
        print(f"K = {K}, k = {k}: ARI(RNA, CNA) = {agreement_rows[-1]['ari_rna_cna']:.3f} | "
              f"ARI(fused K={K}, fused K={K_NEIGHBORS}) = {agreement_rows[-1]['ari_fused_vs_primary_fused']:.3f} | "
              f"discordant fraction = {agreement_rows[-1]['discordant_fraction']:.1%}")

pd.DataFrame(agreement_rows).to_csv(OUT / "snf_agreement.csv", index=False)

# ==================================================================================
# DISCORDANT TUMOURS
# ==================================================================================
groups = pd.DataFrame(index=sample_ids)
for method in METHODS:
    for k in KS:
        rna, cna, fused = (labels[(method, s, k)] for s in ("RNA", "CNA", "fused"))
        cna_matched = match_to_reference(rna, cna, k)
        fused_matched = match_to_reference(rna, fused, k)
        groups[f"discordant_{method}_k{k}"] = (cna_matched != rna).astype(int)
        groups[f"category_{method}_k{k}"] = categorise(rna, cna_matched, fused_matched)
        groups[f"fused_{method}_k{k}"] = fused

groups.rename_axis("sample_id").to_csv(OUT / "discordance_groups.csv")

print(f"\n{'=' * 80}\nDISCORDANT TUMOURS (primary definition: spectral, k = 2)")
print(groups["category_spectral_k2"].value_counts().to_string())

# ==================================================================================
# FIGURE: fused network sorted by the fused clusters (primary definition)
# ==================================================================================
fused_k2 = labels[("spectral", "fused", 2)]
order = np.argsort(fused_k2, kind="stable")
W = primary["fused"][np.ix_(order, order)].copy()
np.fill_diagonal(W, 0)

fig, ax = plt.subplots(figsize=(6.5, 6))
image = ax.imshow(W, cmap="viridis", vmax=np.percentile(W, 99))
boundaries = np.cumsum(np.bincount(fused_k2))[:-1]
for b in boundaries:
    ax.axhline(b - 0.5, color="white", lw=1)
    ax.axvline(b - 0.5, color="white", lw=1)
ax.set_title(f"SNF fused network (K = {K_NEIGHBORS}), patients sorted by fused cluster (k = 2)")
ax.set_xlabel("Patients")
ax.set_ylabel("Patients")
fig.colorbar(image, ax=ax, label="Fused similarity")
fig.tight_layout()
fig.savefig(FIGS / "snf_fused_network.png", dpi=200)
plt.close(fig)

print(f"\nDone in {time.time() - t0:.0f}s\nResults saved in {OUT}\nFigure saved in {FIGS}")