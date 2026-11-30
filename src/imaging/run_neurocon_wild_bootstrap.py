
"""
NEURAVIA - Neurocon MRI Wild Bootstrap-t Validation

Exploratory PD vs NORMAL group comparison.

Model:
    log(region_volume) ~ diagnosis + age + sex + log(ICV)

Method:
    Restricted wild bootstrap-t
    Rademacher weights
    HC3-studentized test statistic
    Two-sided empirical p-values
    Benjamini-Hochberg FDR correction

The bootstrap is conducted under the null hypothesis
of no diagnosis effect, retaining the covariates.

Results are exploratory and not clinical validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.stats.multitest import multipletests


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "dataset/processed/imaging/mri/features/"
    / "neurocon_mri_features.csv"
)

OUTPUT = (
    ROOT
    / "reports/neurocon_mri_analysis/wild_bootstrap"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 5000
RANDOM_SEED = 2026
QC_THRESHOLD = 0.70

REGIONS = [
    "cerebral_white_matter_mm3",
    "cerebral_cortex_mm3",
    "lateral_ventricles_mm3",
    "inferior_lateral_ventricles_mm3",
    "cerebellum_white_matter_mm3",
    "cerebellum_cortex_mm3",
    "thalamus_mm3",
    "caudate_mm3",
    "putamen_mm3",
    "pallidum_mm3",
    "hippocampus_mm3",
    "amygdala_mm3",
    "accumbens_mm3",
    "ventral_dc_mm3",
    "3rd_ventricle_mm3",
    "4th_ventricle_mm3",
    "brain-stem_mm3",
    "csf_mm3",
]


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_cohort(df, qc=False):

    data = df.copy()

    data = data[
        data["diagnosis"].isin(["PD", "NORMAL"])
    ].copy()

    if qc:

        data["qc_general_grey_matter"] = pd.to_numeric(
            data["qc_general_grey_matter"],
            errors="coerce"
        )

        data = data[
            data["qc_general_grey_matter"] >= QC_THRESHOLD
        ].copy()

    data["age"] = pd.to_numeric(
        data["age"],
        errors="coerce"
    )

    data["ICV_mm3"] = pd.to_numeric(
        data["ICV_mm3"],
        errors="coerce"
    )

    data["sex"] = (
        data["sex"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    data = data[
        data["sex"].isin(["M", "F"])
    ].copy()

    data = data.dropna(
        subset=["age", "ICV_mm3"]
    )

    data = data[
        (data["age"] > 0)
        & (data["ICV_mm3"] > 0)
    ].copy()

    data["diagnosis_PD"] = (
        data["diagnosis"] == "PD"
    ).astype(int)

    data["sex_M"] = (
        data["sex"] == "M"
    ).astype(int)

    return data.reset_index(drop=True)


# ============================================================
# HC3 REGRESSION UTILITIES
# ============================================================

def hc3_fit(y, X, coefficient_index):

    """
    Fit OLS and calculate HC3 robust standard error
    using matrix operations.
    """

    n, p = X.shape

    bread = np.linalg.inv(X.T @ X)

    beta = bread @ X.T @ y

    residuals = y - X @ beta

    leverage = np.sum(
        (X @ bread) * X,
        axis=1
    )

    leverage = np.clip(
        leverage,
        0,
        0.999999
    )

    adjusted_residuals = (
        residuals / (1.0 - leverage)
    )

    weighted_X = (
        X * adjusted_residuals[:, None]
    )

    meat = weighted_X.T @ weighted_X

    covariance = bread @ meat @ bread

    variance = covariance[
        coefficient_index,
        coefficient_index
    ]

    if not np.isfinite(variance) or variance <= 0:
        return None

    se = np.sqrt(variance)

    t_statistic = (
        beta[coefficient_index] / se
    )

    return {
        "beta": beta[coefficient_index],
        "se": se,
        "t": t_statistic,
        "residuals": residuals,
        "leverage": leverage,
    }


# ============================================================
# DESIGN MATRIX
# ============================================================

def build_design(data):

    age = data["age"].to_numpy(dtype=float)

    log_icv = np.log(
        data["ICV_mm3"].to_numpy(dtype=float)
    )

    if age.std() == 0 or log_icv.std() == 0:
        raise ValueError(
            "Age or ICV has zero variance."
        )

    age_z = (
        age - age.mean()
    ) / age.std()

    log_icv_z = (
        log_icv - log_icv.mean()
    ) / log_icv.std()

    diagnosis = data[
        "diagnosis_PD"
    ].to_numpy(dtype=float)

    sex = data[
        "sex_M"
    ].to_numpy(dtype=float)

    # Full model:
    # intercept, diagnosis, age, sex, log(ICV)

    X_full = np.column_stack([
        np.ones(len(data)),
        diagnosis,
        age_z,
        sex,
        log_icv_z,
    ])

    # Reduced model:
    # intercept, age, sex, log(ICV)

    X_reduced = np.column_stack([
        np.ones(len(data)),
        age_z,
        sex,
        log_icv_z,
    ])

    return X_full, X_reduced


# ============================================================
# WILD BOOTSTRAP-T TEST
# ============================================================

def analyze_region(data, feature, rng):

    values = pd.to_numeric(
        data[feature],
        errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(values)
        & (values > 0)
    )

    subset = data.loc[
        valid
    ].reset_index(drop=True)

    values = values[valid]

    labels = subset[
        "diagnosis_PD"
    ].to_numpy(dtype=int)

    if len(np.unique(labels)) != 2:
        return None

    if len(subset) <= 6:
        return None

    y = np.log(values)

    X_full, X_reduced = build_design(subset)

    # Diagnosis is column 1 in the full design.

    coefficient_index = 1

    # --------------------------------------------------------
    # Observed HC3-studentized statistic
    # --------------------------------------------------------

    observed = hc3_fit(
        y,
        X_full,
        coefficient_index
    )

    if observed is None:
        return None

    observed_beta = float(observed["beta"])

    observed_se = float(observed["se"])

    observed_t = float(observed["t"])

    # --------------------------------------------------------
    # Restricted null model
    # --------------------------------------------------------

    reduced_bread = np.linalg.inv(
        X_reduced.T @ X_reduced
    )

    reduced_beta = (
        reduced_bread
        @ X_reduced.T
        @ y
    )

    fitted_null = X_reduced @ reduced_beta

    reduced_residuals = (
        y - fitted_null
    )

    reduced_leverage = np.sum(
        (X_reduced @ reduced_bread)
        * X_reduced,
        axis=1
    )

    reduced_leverage = np.clip(
        reduced_leverage,
        0,
        0.999999
    )

    # HC3 leverage-adjusted residuals

    adjusted_residuals = (
        reduced_residuals
        / (1.0 - reduced_leverage)
    )

    # --------------------------------------------------------
    # Wild bootstrap
    # --------------------------------------------------------

    bootstrap_statistics = np.empty(
        N_BOOTSTRAPS
    )

    successful = 0

    for b in range(N_BOOTSTRAPS):

        # Rademacher weights: -1 or +1

        weights = rng.choice(
            [-1.0, 1.0],
            size=len(y)
        )

        bootstrap_y = (
            fitted_null
            + adjusted_residuals * weights
        )

        bootstrap_fit = hc3_fit(
            bootstrap_y,
            X_full,
            coefficient_index
        )

        if bootstrap_fit is None:
            continue

        bootstrap_t = bootstrap_fit["t"]

        if not np.isfinite(bootstrap_t):
            continue

        bootstrap_statistics[successful] = (
            bootstrap_t
        )

        successful += 1

    if successful < 0.99 * N_BOOTSTRAPS:

        raise RuntimeError(
            f"Too many failed bootstrap samples: {feature}"
        )

    bootstrap_statistics = (
        bootstrap_statistics[:successful]
    )

    # --------------------------------------------------------
    # Two-sided empirical p-value
    # --------------------------------------------------------

    p_value = (
        1 + np.sum(
            np.abs(bootstrap_statistics)
            >= abs(observed_t)
        )
    ) / (successful + 1)

    return {

        "feature": feature,

        "participants": len(subset),

        "PD": int(labels.sum()),

        "NORMAL": int(
            len(labels) - labels.sum()
        ),

        "observed_log_beta": observed_beta,

        "observed_HC3_SE": observed_se,

        "observed_HC3_t": observed_t,

        "observed_percent_difference": (
            100 * (np.exp(observed_beta) - 1)
        ),

        "wild_bootstrap_p": p_value,

        "bootstraps_requested": N_BOOTSTRAPS,

        "bootstraps_successful": successful,

    }


# ============================================================
# FDR CORRECTION
# ============================================================

def apply_fdr(results):

    results = results.copy()

    results["fdr_q"] = multipletests(
        results["wild_bootstrap_p"].to_numpy(),
        method="fdr_bh"
    )[1]

    results["fdr_significant"] = (
        results["fdr_q"] < 0.05
    )

    return results


# ============================================================
# COHORT ANALYSIS
# ============================================================

def run_cohort(data, cohort_name, seed):

    print("\n" + "=" * 65)

    print("COHORT:", cohort_name)

    print("=" * 65)

    print("Participants:", len(data))

    print(
        "PD:",
        int(data["diagnosis_PD"].sum())
    )

    print(
        "NORMAL:",
        int((data["diagnosis_PD"] == 0).sum())
    )

    rng = np.random.default_rng(seed)

    results = []

    for feature in REGIONS:

        print(
            "\nTesting:",
            feature,
            flush=True
        )

        result = analyze_region(
            data,
            feature,
            rng
        )

        if result is not None:
            results.append(result)

    output = pd.DataFrame(results)

    if len(output) != len(REGIONS):

        raise RuntimeError(
            "Some regions did not produce valid results."
        )

    output = apply_fdr(output)

    output["cohort"] = cohort_name

    output_path = (
        OUTPUT / f"{cohort_name}_results.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    print("\nRESULTS")

    print(
        output[
            [
                "feature",
                "observed_percent_difference",
                "observed_HC3_t",
                "wild_bootstrap_p",
                "fdr_q",
                "fdr_significant",
            ]
        ].to_string(index=False)
    )

    print(
        "\nFDR-significant regions:",
        int(output["fdr_significant"].sum())
    )

    print("\nSaved:", output_path)

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    print("NEURAVIA WILD BOOTSTRAP MRI VALIDATION")

    print("Loading dataset...")

    source = pd.read_csv(INPUT)

    required = {
        "subject_id",
        "diagnosis",
        "age",
        "sex",
        "ICV_mm3",
        "qc_general_grey_matter",
        *REGIONS,
    }

    missing = required - set(source.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if source["subject_id"].duplicated().any():

        raise ValueError(
            "Duplicate participant IDs detected."
        )

    full = prepare_cohort(
        source,
        qc=False
    )

    qc = prepare_cohort(
        source,
        qc=True
    )

    print("\nCOHORT VALIDATION")

    print("Full cohort:", len(full))

    print("QC-filtered cohort:", len(qc))

    if len(full) != 43 or len(qc) != 41:

        raise RuntimeError(
            "Unexpected cohort sizes. "
            "Check the input dataset."
        )

    full_results = run_cohort(
        full,
        "full_cohort",
        RANDOM_SEED
    )

    qc_results = run_cohort(
        qc,
        "qc_filtered",
        RANDOM_SEED + 1
    )

    combined = pd.concat(
        [full_results, qc_results],
        ignore_index=True
    )

    combined_path = (
        OUTPUT / "combined_results.csv"
    )

    combined.to_csv(
        combined_path,
        index=False
    )

    print("\n" + "=" * 65)

    print("WILD BOOTSTRAP ANALYSIS COMPLETED")

    print("=" * 65)

    print("Full cohort:", len(full_results))

    print("QC-filtered cohort:", len(qc_results))

    print("Total analyses:", len(combined))

    print("Output directory:", OUTPUT)


if __name__ == "__main__":

    main()
