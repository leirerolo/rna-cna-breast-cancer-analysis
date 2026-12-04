"""
SURVIVAL ANALYSIS: do discordant tumours have a different prognosis?

PRE-SPECIFIED PRIMARY ANALYSIS:
  discordant vs concordant tumours (spectral clustering, k = 2), overall survival,
  Cox model adjusted for age (per 10 years), stage (I / II / III-IV) and PAM50
  subtype (reference LumA), on complete cases. Reference group: concordant

SECONDARY: 
  the unadjusted model, progression-free survival, 
  k = 3, hierarchical clustering definition

EXPLORATORY: 
  survival of the SNF fused clusters

Patients with non-positive follow-up time are excluded (EXCLUDE_NON_POSITIVE_TIMES)
Kaplan-Meier curves and the log-rank test are shown for every grouping

(first run clinical_covariates.py, snf_clustering.py, then this script)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
CLUSTERING = ROOT / "results" / "clustering"
OUT = ROOT / "results" / "survival"
FIGS = ROOT / "results" / "figures" / "survival"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

ENDPOINTS = ("OS", "PFS") #OS is the principal endpoint
EXCLUDE_NON_POSITIVE_TIMES = True
PLOT_MAX_MONTHS = 120 #only for the plots (few patients are followed longer)

PRIMARY = "discordant_spectral_k2"
DISCORDANCE_NAMES = {0: "concordant", 1: "discordant"}

cov = pd.read_csv(P / "clinical_covariates.csv", index_col="SAMPLE_ID")
groups = pd.read_csv(CLUSTERING / "discordance_groups.csv", index_col="sample_id")


def adjustment_columns(frame):
    #age (per 10 years), stage dummies (reference I) and subtype dummies (reference LumA)
    stage = pd.get_dummies(frame["STAGE_GROUP"], prefix="stage", dtype=float).drop(columns="stage_I")
    subtype = pd.get_dummies(frame["SUBTYPE"], prefix="subtype", dtype=float).drop(
        columns="subtype_BRCA_LumA")
    return pd.concat([frame[["AGE_10Y"]], stage, subtype], axis=1)


def fit_cox(frame, reference, adjusted):
    #Cox model with the group dummies (and, if adjusted, the covariates)
    dummies = pd.get_dummies(frame["group"], prefix="group", dtype=float).drop(
        columns=f"group_{reference}")
    parts = [dummies, adjustment_columns(frame)] if adjusted else [dummies]
    data = pd.concat(parts + [frame[["duration", "event"]]], axis=1)

    cph = CoxPHFitter()
    cph.fit(data, duration_col="duration", event_col="event")

    ph_min_p = float("nan")
    try:   # proportional hazards check (Schoenfeld residuals, rank time transform)
        ph_min_p = float(proportional_hazard_test(cph, data, time_transform="rank").summary["p"].min())
    except Exception as error:
        print("   (proportional hazards test failed:", error, ")")
    return cph, ph_min_p


def analyze(grouping, name, analysis_type, reference=None, names=None):
    #grouping: Series indexed by SAMPLE_ID. reference: reference group (default: the largest)
    rows = []
    fig, axes = plt.subplots(1, len(ENDPOINTS), figsize=(6.5 * len(ENDPOINTS), 5))

    for ax, endpoint in zip(axes, ENDPOINTS):
        frame = cov.join(grouping.rename("group"), how="inner")
        frame = frame.assign(duration=frame[f"{endpoint}_MONTHS"], event=frame[f"{endpoint}_EVENT"])
        valid = frame["duration"].notna() & frame["event"].notna()
        n_non_positive = int((valid & (frame["duration"] <= 0)).sum())
        if EXCLUDE_NON_POSITIVE_TIMES:
            valid &= frame["duration"] > 0
        frame = frame[valid]

        ref = reference if reference is not None else frame["group"].value_counts().idxmax()
        logrank_p = multivariate_logrank_test(
            frame["duration"], frame["group"], frame["event"]).p_value

        print(f"\n{name} | {endpoint}: {len(frame)} patients, {int(frame['event'].sum())} events "
              f"({n_non_positive} with non-positive time excluded), log-rank p = {logrank_p:.4f}, "
              f"reference = {ref}")
        print(frame.groupby("group")["event"].agg(patients="size", events="sum").to_string())

        for g in sorted(frame["group"].unique()):
            sub = frame[frame["group"] == g]
            label = names.get(g, g) if names else g
            KaplanMeierFitter().fit(
                sub["duration"], sub["event"],
                label=f"{label} (n={len(sub)}, events={int(sub['event'].sum())})",
            ).plot_survival_function(ax=ax, ci_show=False)
        ax.set_xlim(0, PLOT_MAX_MONTHS)
        ax.set_xlabel("Months")
        ax.set_ylabel("Survival probability")
        ax.set_title(f"{endpoint} (log-rank p = {logrank_p:.3f})")

        for model_name, adjusted in (("unadjusted", False), ("adjusted", True)):
            data = frame[frame["COMPLETE_CASE"]] if adjusted else frame
            try:
                cph, ph_min_p = fit_cox(data, ref, adjusted)
            except Exception as error: #like a group that coincides with a subtype (collinearity)
                print(f"   {model_name} Cox model FAILED ({type(error).__name__}): "
                      "probably collinearity between the group and the covariates")
                rows.append({"grouping": name, "analysis_type": analysis_type, "endpoint": endpoint,
                             "model": model_name, "n": len(data), "events": int(data["event"].sum()),
                             "reference": ref, "note": f"failed: {type(error).__name__}"})
                continue
            summary = cph.summary
            for term in [t for t in summary.index if t.startswith("group_")]:
                row = summary.loc[term]
                rows.append({
                    "grouping": name, "analysis_type": analysis_type,
                    "endpoint": endpoint, "model": model_name,
                    "n": len(data), "events": int(data["event"].sum()),
                    "reference": ref, "term": term,
                    "hr": row["exp(coef)"],
                    "hr_ci_lower": row["exp(coef) lower 95%"],
                    "hr_ci_upper": row["exp(coef) upper 95%"],
                    "p": row["p"],
                    "logrank_p": logrank_p,
                    "ph_test_min_p": ph_min_p,
                    "note": "",
                })

    fig.suptitle(f"Kaplan-Meier: {name} ({analysis_type})")
    fig.tight_layout()
    fig.savefig(FIGS / f"km_{name}.png", dpi=200)
    plt.close(fig)
    return rows


# ==================================================================================
# ANALYSIS
# ==================================================================================
analyses = [
    (PRIMARY, "primary", 0, DISCORDANCE_NAMES),
    ("discordant_spectral_k3", "secondary", 0, DISCORDANCE_NAMES),
    ("discordant_hierarchical_k2", "secondary", 0, DISCORDANCE_NAMES),
    ("discordant_hierarchical_k3", "secondary", 0, DISCORDANCE_NAMES),
    ("fused_spectral_k2", "exploratory", None, None),
    ("fused_spectral_k3", "exploratory", None, None),
]

all_rows = []
for column, analysis_type, reference, names in analyses:
    all_rows += analyze(groups[column], column, analysis_type, reference, names)

results = pd.DataFrame(all_rows)
results.to_csv(OUT / "survival_results.csv", index=False)

# ==================================================================================
# SUMMARY
# ==================================================================================
columns = ["grouping", "endpoint", "model", "n", "events", "term", "hr",
           "hr_ci_lower", "hr_ci_upper", "p", "ph_test_min_p", "note"]

print("\n" + "=" * 90 + "\nPRIMARY RESULT (OS, adjusted Cox, discordant vs concordant)")
primary = results[(results["grouping"] == PRIMARY) & (results["endpoint"] == "OS")
                  & (results["model"] == "adjusted")]
print(primary[columns].round(3).to_string(index=False))

print("\n" + "=" * 90 + "\nALL ANALYSES")
print(results[["analysis_type"] + columns].round(3).to_string(index=False))
print(f"\nResults saved in {OUT}\nFigures saved in {FIGS}")