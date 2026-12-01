"""
CLUSTERING - K-MEANS

- RNA and CNA analysed independently
- k = 2 and k = 3
- RNA: log2(x + 1)
- CNA: log2, continuous

Hyperparameter optimization:
- Optuna, 30 trials per modality and k
- 5-fold KFold cross-validation
- Objective: maximize mean validation silhouette score

Evaluation:
- Hopkins statistic
- Silhouette
- Calinski-Harabasz
- Davies-Bouldin
- ARI with PAM50 subtype (descriptive only)
- Cluster sizes
- Bootstrap cluster stability
- Agreement between RNA and CNA clusterings

Visualization:
- 2-component PCA of the same matrix used for clustering
- coloured by PAM50 subtype and K-Means cluster
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import joblib

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score
)
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))

from clustering_data import load_clustering_data, prepare_matrix

OUT = ROOT / "results" / "clustering"
FIGS = ROOT / "results" / "figures" / "clustering"
MODELS = ROOT / "models" / "clustering"

OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = (2, 3)

N_TRIALS = 30
N_FOLDS = 5

HOPKINS_REPEATS = 10
BOOTSTRAP_REPEATS = 1000

SUBTYPE_COLORS = {
    "BRCA_Basal": "tab:red",
    "BRCA_Her2": "tab:green",
    "BRCA_LumA": "tab:blue",
    "BRCA_LumB": "tab:orange",
}


# ==================================================================================
# HOPKINS STATISTIC
# ==================================================================================

#~0.5 = approximately random distribution
#~1 = tendency towards clustering
def hopkins(X, repeats=HOPKINS_REPEATS, seed=SEED):
    rng = np.random.default_rng(seed)

    n, d = X.shape
    m = max(10, int(0.1 * n))
    m = min(m, n - 1)

    nn = NearestNeighbors().fit(X)
    low = X.min(axis=0)
    high = X.max(axis=0)
    values = []

    for _ in range(repeats):
        sample = X[rng.choice(n, size=m, replace=False)]

        w = nn.kneighbors(
            sample,
            n_neighbors=2
        )[0][:, 1]

        synthetic = rng.uniform(
            low,
            high,
            size=(m, d)
        )

        u = nn.kneighbors(
            synthetic,
            n_neighbors=1
        )[0][:, 0]

        values.append(u.sum() / (u.sum() + w.sum()))
    return float(np.mean(values)), float(np.std(values))


# ==================================================================================
# OPTUNA: HYPERPARAMETER OPTIMIZATION
# ==================================================================================

#using 5-fold CV, and k fixed to 2 or 3
#objective: mean silhouette score on validation folds
def objective(trial, X, k, modality):

    init = trial.suggest_categorical(
        "init",
        ["k-means++", "random"]
    )
    n_init = trial.suggest_int(
        "n_init",
        5,
        30
    )
    max_iter = trial.suggest_int(
        "max_iter",
        100,
        500,
        step=100
    )
    tol = trial.suggest_float(
        "tol",
        1e-5,
        1e-2,
        log=True
    )
    cv = KFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )
    fold_scores = []

    #we use the original, unprocessed data for cross-validation
    X_raw = X.to_numpy(dtype=np.float64)
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_raw), start=1):
        X_train_raw = X_raw[train_idx]
        X_val_raw = X_raw[val_idx]

        #preprocessing is fitted only on the training fold
        if modality == "RNA":
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_val = scaler.transform(X_val_raw)

        elif modality == "CNA":
            #we use training-fold means to centre both sets
            train_means = X_train_raw.mean(axis=0)
            X_train = X_train_raw - train_means
            X_val = X_val_raw - train_means
        else:
            raise ValueError("modality must be 'RNA' or 'CNA'")

        model = KMeans(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=SEED
        )
        model.fit(X_train)
        val_labels = model.predict(X_val)

        #Silhouette requires at least 2 clusters and fewer clusters than observations
        n_labels = len(np.unique(val_labels))
        if n_labels < 2 or n_labels >= len(val_labels):
            score = -1.0
        else:
            score = silhouette_score(
                X_val,
                val_labels
            )
        fold_scores.append(score)

    trial.set_user_attr("fold_scores", fold_scores)
    return float(np.mean(fold_scores))



# ==================================================================================
# BOOTSTRAP: CLUSTER STABILITY
# ==================================================================================

#we fit k-means on bootstrap samples and predict the original observations
#then we compare those assignments with the original clustering
#(Adjusted Rand Index)
def bootstrap_stability(
    X,
    reference_labels,
    best_params,
    k,
    repeats=BOOTSTRAP_REPEATS,
    seed=SEED
):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    ari_values = []

    for b in range(repeats):
        bootstrap_idx = rng.choice(
            n,
            size=n,
            replace=True
        )
        X_boot = X[bootstrap_idx]
        model = KMeans(
            n_clusters=k,
            random_state=SEED + b,
            **best_params
        )
        model.fit(X_boot)
        bootstrap_labels = model.predict(X)
        ari = adjusted_rand_score(
            reference_labels,
            bootstrap_labels
        )
        ari_values.append(ari)
    ari_values = np.asarray(ari_values)

    return {
        "bootstrap_ari_mean": float(np.mean(ari_values)),
        "bootstrap_ari_std": float(np.std(ari_values)),
        "bootstrap_ari_ci_lower": float(
            np.percentile(ari_values, 2.5)
        ),
        "bootstrap_ari_ci_upper": float(
            np.percentile(ari_values, 97.5)
        ),
        "bootstrap_ari_values": ari_values
    }


# ==================================================================================
# BOOTSTRAP: AGREEMENT BETWEEN RNA AND CNA
# ==================================================================================

#now we perform a paired bootstrap to estimate the uncertainty of the ARI
#between RNA and CNA cluster assignments
def bootstrap_modality_agreement(
    labels_rna,
    labels_cna,
    repeats=BOOTSTRAP_REPEATS,
    seed=SEED
):
    rng = np.random.default_rng(seed)
    n = len(labels_rna)
    ari_values = []

    for _ in range(repeats):
        idx = rng.choice(
            n,
            size=n,
            replace=True
        )
        ari = adjusted_rand_score(
            labels_rna[idx],
            labels_cna[idx]
        )
        ari_values.append(ari)
    ari_values = np.asarray(ari_values)

    return {
        "ari_mean": float(np.mean(ari_values)),
        "ari_ci_lower": float(np.percentile(ari_values, 2.5)),
        "ari_ci_upper": float(np.percentile(ari_values, 97.5))
    }


# ==================================================================================
# DATA
# ==================================================================================

data = load_clustering_data()
subtype = data["subtype"]
sample_ids = subtype.index

labels = {}
coords = {}
ratios = {}

metric_rows = []
fold_rows = []
bootstrap_rows = []
trial_tables = {}


# ==================================================================================
# CLUSTERING PER MODALITY
# ==================================================================================

for modality in ("RNA", "CNA"):
    print(
        f"\n{'=' * 80}\n"
        f"{modality}: {data[modality].shape[1]} variables, "
        f"{len(sample_ids)} samples"
    )
    #prepare the matrix using the modality-specific transformations
    X = prepare_matrix(
        data[modality],
        modality
    )
    if not np.isfinite(X).all():
        raise ValueError(
            f"{modality} contains NaN or infinite values."
        )
    #Hopkins statistic on the complete matrix
    h_all, h_all_sd = hopkins(X)
    print(
        f"Hopkins: {h_all:.3f} +/- {h_all_sd:.3f}"
    )
    #PCA for visualization
    pca = PCA(
        n_components=2,
        random_state=SEED
    )
    coords[modality] = pca.fit_transform(X)
    ratios[modality] = pca.explained_variance_ratio_

    joblib.dump(
        pca,
        MODELS / f"pca_2d_{modality}.joblib"
    )
    print(
        f"PCA: PC1 {ratios[modality][0]:.1%} | "
        f"PC2 {ratios[modality][1]:.1%}"
    )
    lab = pd.DataFrame(index=sample_ids)

    # --------------------------------------------------------------------------
    # OPTUNA AND FINAL MODEL FOR EACH K
    # --------------------------------------------------------------------------
    for k in KS:
        print(f"\n--- {modality}: k = {k} ---")

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=SEED
            )
        )
        study.optimize(
            lambda trial: objective(
                trial,
                data[modality],
                k,
                modality
            ),
            n_trials=N_TRIALS
        )
        best_params = study.best_params
        print(f"Best parameters: {best_params}")
        print(
            f"Best CV silhouette: "
            f"{study.best_value:.4f}"
        )
        
        #save Optuna trials
        trials_df = study.trials_dataframe()
        trials_df.to_csv(
            OUT / f"kmeans_trials_{modality}_k{k}.csv",
            index=False
        )
        trial_tables[(modality, k)] = trials_df
        
        #save individual fold scores
        for trial in study.trials:
            fold_scores = trial.user_attrs.get(
                "fold_scores",
                []
            )
            for fold, score in enumerate(
                fold_scores,
                start=1
            ):
                fold_rows.append({
                    "modality": modality,
                    "k": k,
                    "trial": trial.number,
                    "fold": fold,
                    "silhouette": score
                })

        # ----------------------------------------------------------------------
        # REFIT FINAL K-MEANS USING ALL SAMPLES
        # ----------------------------------------------------------------------
        km = KMeans(
            n_clusters=k,
            random_state=SEED,
            **best_params
        )
        km.fit(X)
        cluster_labels = km.labels_
        lab[f"k{k}"] = cluster_labels

        #save fitted model
        joblib.dump(
            km,
            MODELS / f"kmeans_{modality}_k{k}.joblib"
        )
        #save predictions
        sizes = (
            pd.Series(cluster_labels)
            .value_counts()
            .sort_index()
            .to_dict()
        )

        # ----------------------------------------------------------------------
        # FINAL EVALUATION
        # ----------------------------------------------------------------------
        row = {
            "modality": modality,
            "k": k,
            "best_cv_silhouette": study.best_value,
            "hopkins": h_all,
            "hopkins_sd": h_all_sd,
            "silhouette": silhouette_score(
                X,
                cluster_labels
            ),
            "calinski_harabasz": calinski_harabasz_score(
                X,
                cluster_labels
            ),
            "davies_bouldin": davies_bouldin_score(
                X,
                cluster_labels
            ),
            "ari_vs_subtype_descriptive": adjusted_rand_score(
                subtype,
                cluster_labels
            ),
            "cluster_sizes": str(sizes),
            "best_params": str(best_params)
        }

        # ----------------------------------------------------------------------
        # BOOTSTRAP STABILITY
        # ----------------------------------------------------------------------
        boot = bootstrap_stability(
            X,
            cluster_labels,
            best_params,
            k
        )
        row["bootstrap_ari_mean"] = boot["bootstrap_ari_mean"]
        row["bootstrap_ari_std"] = boot["bootstrap_ari_std"]
        row["bootstrap_ari_ci_lower"] = boot["bootstrap_ari_ci_lower"]
        row["bootstrap_ari_ci_upper"] = boot["bootstrap_ari_ci_upper"]

        bootstrap_rows.append({
            "modality": modality,
            "k": k,
            **{
                key: value
                for key, value in boot.items()
                if key != "bootstrap_ari_values"
            }
        })
        pd.DataFrame({
            "bootstrap_ari": boot["bootstrap_ari_values"]
        }).to_csv(
            OUT / f"bootstrap_stability_{modality}_k{k}.csv",
            index=False
        )
        metric_rows.append(row)

        print(f"Cluster sizes: {sizes}")
        print(
            f"Silhouette: {row['silhouette']:.3f} | "
            f"Calinski-Harabasz: "
            f"{row['calinski_harabasz']:.1f} | "
            f"Davies-Bouldin: {row['davies_bouldin']:.3f}"
        )
        print(
            f"ARI with PAM50 (descriptive only): "
            f"{row['ari_vs_subtype_descriptive']:.3f}"
        )
        print(
            f"Bootstrap stability ARI: "
            f"{row['bootstrap_ari_mean']:.3f} "
            f"(95% CI: "
            f"{row['bootstrap_ari_ci_lower']:.3f}-"
            f"{row['bootstrap_ari_ci_upper']:.3f})"
        )
        print(
            pd.crosstab(
                subtype,
                lab[f"k{k}"]
            )
        )
    labels[modality] = lab
    lab.rename_axis("sample_id").to_csv(
        OUT / f"labels_kmeans_{modality}.csv"
    )


# ==================================================================================
# SAVE EVALUATION AND CV RESULTS
# ==================================================================================

pd.DataFrame(metric_rows).to_csv(
    OUT / "kmeans_results.csv",
    index=False
)
pd.DataFrame(fold_rows).to_csv(
    OUT / "kmeans_cv_folds.csv",
    index=False
)
pd.DataFrame(bootstrap_rows).to_csv(
    OUT / "kmeans_bootstrap_stability.csv",
    index=False
)


# ==================================================================================
# AGREEMENT BETWEEN RNA AND CNA CLUSTERINGS
# ==================================================================================

print(
    f"\n{'=' * 80}\n"
    "RNA vs CNA clusterings"
)
agreement_rows = []

for k in KS:
    labels_rna = labels["RNA"][f"k{k}"].to_numpy()
    labels_cna = labels["CNA"][f"k{k}"].to_numpy()

    ari = adjusted_rand_score(
        labels_rna,
        labels_cna
    )
    boot_agreement = bootstrap_modality_agreement(
        labels_rna,
        labels_cna
    )
    agreement_rows.append({
        "k": k,
        "ari_rna_cna": ari,
        "bootstrap_ari_mean": boot_agreement["ari_mean"],
        "bootstrap_ci_lower": boot_agreement["ari_ci_lower"],
        "bootstrap_ci_upper": boot_agreement["ari_ci_upper"]
    })
    print(f"\nk = {k}: ARI(RNA, CNA) = {ari:.3f}")
    print(
        pd.crosstab(
            labels["RNA"][f"k{k}"].rename("RNA cluster"),
            labels["CNA"][f"k{k}"].rename("CNA cluster")
        )
    )
pd.DataFrame(agreement_rows).to_csv(
    OUT / "kmeans_rna_cna_agreement.csv",
    index=False
)


# ==================================================================================
# FIGURE: PCA COLOURED BY PAM50 AND K-MEANS CLUSTERS
# ==================================================================================

fig, axes = plt.subplots(
    2,
    1 + len(KS),
    figsize=(5.8 * (1 + len(KS)), 10)
)

for row, modality in enumerate(("RNA", "CNA")):
    xy = coords[modality]
    ratio = ratios[modality]

    #PAM50 subtype
    ax = axes[row, 0]
    for name, color in SUBTYPE_COLORS.items():
        mask = (subtype == name).to_numpy()
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=14,
            alpha=0.7,
            color=color,
            label=f"{name.replace('BRCA_', '')} (n={mask.sum()})"
        )
    ax.set_title(f"{modality}: PAM50 subtype")
    ax.legend(fontsize=8)

    #K-means clusters
    for col, k in enumerate(KS, start=1):
        ax = axes[row, col]
        cluster = labels[modality][f"k{k}"].to_numpy()
        
        for c in range(k):
            mask = cluster == c
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=14,
                alpha=0.7,
                color=f"C{c}",
                label=f"cluster {c} (n={mask.sum()})"
            )
        ax.set_title(
            f"{modality}: K-Means, k = {k}"
        )
        ax.legend(fontsize=8)

    for ax in axes[row]:
        ax.set_xlabel(
            f"PC1 ({ratio[0]:.1%})"
        )
        ax.set_ylabel(
            f"PC2 ({ratio[1]:.1%})"
        )

fig.suptitle(
    "PCA of all variables, coloured by PAM50 subtype and K-Means cluster"
)
fig.tight_layout()
fig.savefig(
    FIGS / "kmeans_pca_overview.png",
    dpi=200
)
plt.close(fig)

print(
    f"\nResults saved in: {OUT}"
    f"\nFigures saved in: {FIGS}"
    f"\nModels saved in: {MODELS}"
)
