"""
CLUSTERING - GAUSSIAN MIXTURE

- RNA and CNA analysed independently, with ALL variables
- k = 2 and k = 3
- RNA: log2(x + 1), standardised | CNA: log2, continuous, centred
- Diagonal and spherical covariance, with n_init = 5 and max_iter = 300

Evaluation:
- BIC for each covariance type, within each modality and k
- Lowest BIC among converged fits used to select the model for each k

Outputs:
- BIC and convergence table
- One model per modality and k
- One label table per modality with sample_id, k2 and k3
- One probability table per modality with component probabilities and maxima
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "Preprocessing"))
from clustering_data import load_clustering_data, prepare_matrix


# ==================================================================================
# PATHS AND CONFIGURATION
# ==================================================================================
OUT = ROOT / "results" / "clustering"
MODELS = ROOT / "Models" / "clustering"

MODALITIES = ("RNA", "CNA")
COMPONENT_COUNTS = (2, 3)

# Diagonal has one variance per feature in each component.
# Spherical uses the same variance for all features in a component.
COVARIANCE_TYPES = ("diag", "spherical")
SEED = 42
N_INIT = 5  # independent restarts for each fit
MAX_ITER = 300  # EM iteration limit for each restart
REG_COVAR = 1e-6  # small regularisation term to keep the variances positive


# ==================================================================================
# BIC: COVARIANCE SELECTION
# ==================================================================================
# For one modality, fit every combination of k and covariance type.
# Return diagnostics for all fits and the converged model with the lowest BIC for each k.
def fit_candidates(matrix, modality):
    results = []
    selected_models = {}
    for k in COMPONENT_COUNTS:
        best_bic = np.inf
        best_result = None
        for covariance_type in COVARIANCE_TYPES:
            model = GaussianMixture(
                n_components=k,
                covariance_type=covariance_type,
                n_init=N_INIT,
                max_iter=MAX_ITER,
                reg_covar=REG_COVAR,
                random_state=SEED,
            ).fit(matrix)
            bic = model.bic(matrix)
            result = {
                "modality": modality,
                "k": k,
                "covariance_type": covariance_type,
                "n_samples": matrix.shape[0],
                "n_features": matrix.shape[1],
                "n_init": N_INIT,
                "reg_covar": REG_COVAR,
                "random_state": SEED,
                "n_iter": model.n_iter_,
                "converged": model.converged_,
                "bic": bic,
                "selected_for_k": False,
            }
            results.append(result)
            print(
                f"{modality} k={k} {covariance_type}: BIC={bic:.2f} "
                f"(converged={model.converged_})",
                flush=True,
            )
            # Compare converged fits on the same data at the same k.
            if model.converged_ and np.isfinite(bic) and bic < best_bic:
                best_bic = bic
                best_result = result
                selected_models[k] = model
        if best_result is not None:
            best_result["selected_for_k"] = True

    return results, selected_models


# ==================================================================================
# MAIN: TRAINING PIPELINE
# ==================================================================================
# Load the shared cohort, fit RNA and CNA separately and collect labels by sample_id.
# Save the BIC table, selected models, assignments and component probabilities.
def main():
    # ==================================================================================
    # DATA
    # ==================================================================================
    data = load_clustering_data()
    sample_ids = data["clinical"].index.rename("sample_id")
    if not sample_ids.is_unique or sample_ids.hasnans:
        raise ValueError("The cohort must have unique, non-missing sample IDs.")
    if len(sample_ids) < max(COMPONENT_COUNTS):
        raise ValueError("The cohort has too few samples for the requested k values.")

    # ==================================================================================
    # CLUSTERING PER MODALITY
    # ==================================================================================
    results = []
    fitted_models = {}
    assignments = {}
    probabilities = {}
    missing_models = []
    for modality in MODALITIES:
        # Fit on the full preprocessed matrix. PCA is used in the visualization script.
        matrix = prepare_matrix(data[modality], modality)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{modality} contains NaN or infinite values after preprocessing.")

        print(f"{modality}: {matrix.shape[0]} samples, {matrix.shape[1]} features", flush=True)
        modality_results, selected_models = fit_candidates(matrix, modality)
        results.extend(modality_results)
        labels = pd.DataFrame(index=sample_ids)
        probs = pd.DataFrame(index=sample_ids)
        for k in COMPONENT_COUNTS:
            if k not in selected_models:
                missing_models.append(f"{modality} k={k}")
                continue
            model = selected_models[k]
            fitted_models[modality, k] = model
            # Save the soft assignments and use the most probable component as the label.
            proba = model.predict_proba(matrix)
            labels[f"k{k}"] = proba.argmax(axis=1)
            probability_columns = [f"p_k{k}_cluster{cluster}" for cluster in range(k)]
            probs[probability_columns] = proba
            probs[f"maxp_k{k}"] = proba.max(axis=1)
        assignments[modality] = labels
        probabilities[modality] = probs

    # ==================================================================================
    # SAVE RESULTS AND MODELS
    # ==================================================================================
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "gmm_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)
    # Keep the BIC diagnostics if a requested model failed to converge.
    if missing_models:
        raise SystemExit(
            f"No converged GMM with finite BIC for {', '.join(missing_models)}. "
            f"See {results_path}."
        )

    MODELS.mkdir(parents=True, exist_ok=True)
    for (modality, k), model in fitted_models.items():
        joblib.dump(model, MODELS / f"gmm_{modality}_k{k}.joblib")
    for modality, labels in assignments.items():
        labels.to_csv(OUT / f"labels_gmm_{modality}.csv")
        probabilities[modality].to_csv(OUT / f"probs_gmm_{modality}.csv")
    print(f"Results saved in {OUT}\nModels saved in {MODELS}")


if __name__ == "__main__":
    main()
