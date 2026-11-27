import numpy as np
import pandas as pd
from scipy.stats import rankdata

RAW_FILE = "evaluation/all_motor_item_analysis.csv"
SIG_FILE = "evaluation/motor_item_significance.csv"
OUT_FILE = "evaluation/motor_item_effect_sizes.csv"

N_BOOTSTRAP = 5000
RANDOM_STATE = 42

descriptions = {
    "NP3SPCH": "Speech",
    "NP3RIGN": "Rigidity - Neck",
    "NP3GAIT": "Gait",
}

raw = pd.read_csv(RAW_FILE)
significance = pd.read_csv(SIG_FILE)

rng = np.random.default_rng(RANDOM_STATE)
results = []

for item in significance["ITEM"]:
    col = f"CHANGE_{item}"
    changes = raw[col].dropna().to_numpy(dtype=float)

    n = len(changes)
    mean_change = np.mean(changes)
    sd_change = np.std(changes, ddof=1)

    # Paired standardized effect size: Cohen's dz
    cohens_dz = mean_change / sd_change if sd_change > 0 else np.nan

    # Participant-level bootstrap confidence intervals
    indices = rng.integers(0, n, size=(N_BOOTSTRAP, n))
    samples = changes[indices]

    bootstrap_means = samples.mean(axis=1)
    bootstrap_sds = samples.std(axis=1, ddof=1)
    bootstrap_dz = np.divide(
        bootstrap_means,
        bootstrap_sds,
        out=np.full(N_BOOTSTRAP, np.nan),
        where=bootstrap_sds > 0
    )

    mean_ci_low, mean_ci_high = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    dz_ci_low, dz_ci_high = np.nanpercentile(
        bootstrap_dz, [2.5, 97.5]
    )

    # Wilcoxon signed-rank matched-pairs rank-biserial correlation
    nonzero = changes[changes != 0]

    if len(nonzero):
        ranks = rankdata(np.abs(nonzero))
        positive_rank_sum = ranks[nonzero > 0].sum()
        negative_rank_sum = ranks[nonzero < 0].sum()

        rank_biserial = (
            positive_rank_sum - negative_rank_sum
        ) / ranks.sum()
    else:
        rank_biserial = np.nan

    results.append({
        "ITEM": item,
        "DESCRIPTION": descriptions.get(item, ""),
        "N": n,
        "MEAN_CHANGE": mean_change,
        "MEAN_CHANGE_CI_LOW": mean_ci_low,
        "MEAN_CHANGE_CI_HIGH": mean_ci_high,
        "COHENS_DZ": cohens_dz,
        "COHENS_DZ_CI_LOW": dz_ci_low,
        "COHENS_DZ_CI_HIGH": dz_ci_high,
        "WILCOXON_RANK_BISERIAL": rank_biserial,
    })

effect_sizes = pd.DataFrame(results)

# Preserve the existing p-values and multiple-testing correction.
final = significance.merge(
    effect_sizes,
    on=["ITEM", "N", "MEAN_CHANGE"],
    how="left"
)

final = final.sort_values("ADJUSTED_P_VALUE")
final.to_csv(OUT_FILE, index=False)

print("\nMOTOR ITEM EFFECT-SIZE ANALYSIS")
print("=" * 85)

columns = [
    "ITEM",
    "DESCRIPTION",
    "MEAN_CHANGE",
    "MEAN_CHANGE_CI_LOW",
    "MEAN_CHANGE_CI_HIGH",
    "COHENS_DZ",
    "WILCOXON_RANK_BISERIAL",
    "ADJUSTED_P_VALUE",
    "SIGNIFICANT_AFTER_CORRECTION",
]

print(final[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", OUT_FILE)
print("Items analysed:", len(final))
print("Bootstrap repetitions per item:", N_BOOTSTRAP)
print("Significant after correction:",
      int(final["SIGNIFICANT_AFTER_CORRECTION"].sum()))
