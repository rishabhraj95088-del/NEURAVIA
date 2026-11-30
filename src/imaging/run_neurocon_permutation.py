
"""
NEURAVIA - Neurocon MRI Permutation Analysis

Exploratory comparison of PD and NORMAL participants
using covariate-adjusted allometric regression.

Method:
- Log-transformed regional brain volumes
- Diagnosis + age + sex + log(ICV)
- HC3-studentized diagnosis statistic
- Freedman-Lane residual permutation
- Two-sided permutation p-values
- Benjamini-Hochberg FDR correction

IMPORTANT:
Residual permutation is approximate under heteroscedasticity.
Results are exploratory, not clinical validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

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
    / "reports/neurocon_mri_analysis/permutation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

N_PERMUTATIONS = 5000
RANDOM_SEED = 42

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
# DATA VALIDATION AND PREPARATION
# ============================================================

def validate_input(df):

    required = {
        "subject_id",
        "diagnosis",
        "age",
        "sex",
        "ICV_mm3",
        "qc_general_grey_matter",
        *REGIONS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["subject_id"].duplicated().any():
        raise ValueError(
            "Duplicate subject IDs detected."
        )

    return True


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
# MODEL DESIGN
# ============================================================

def build_design(data, labels):

    age = data["age"].to_numpy(dtype=float)

    log_icv = np.log(
        data["ICV_mm3"].to_numpy(dtype=float)
    )

    age_sd = age.std(ddof=0)
    icv_sd = log_icv.std(ddof=0)

    if age_sd == 0 or icv_sd == 0:
        raise ValueError(
            "Age or ICV has zero variance."
        )

    design = pd.DataFrame({

        "diagnosis_PD": np.asarray(
            labels,
            dtype=float
        ),

        "age_z": (
            age - age.mean()
        ) / age_sd,

        "sex_M": data["sex_M"].to_numpy(
            dtype=float
        ),

        "log_ICV_z": (
            log_icv - log_icv.mean()
        ) / icv_sd,

    })

    return sm.add_constant(
        design,
        has_constant="add"
    )


# ============================================================
# HC3-STUDENTIZED FREEDMAN-LANE TEST
# ============================================================

def analyze_region(data, feature, rng):

    values = pd.to_numeric(
        data[feature],
        errors="coerce"
    ).to_numpy(dtype=float)

    icv = data["ICV_mm3"].to_numpy(
        dtype=float
    )

    labels = data["diagnosis_PD"].to_numpy(
        dtype=int
    )

    valid = (
        np.isfinite(values)
        & np.isfinite(icv)
        & (values > 0)
        & (icv > 0)
    )

    values = values[valid]
    labels = labels[valid]

    subset = data.loc[
        valid
    ].reset_index(drop=True)

    if len(np.unique(labels)) != 2:
        return None

    if len(subset) <= 5:
        return None

    log_values = np.log(values)

    design = build_design(
        subset,
        labels
    )

    # --------------------------------------------------------
    # Observed full model
    # --------------------------------------------------------

    observed_fit = sm.OLS(
        log_values,
        design
    ).fit(cov_type="HC3")

    observed_beta = float(
        observed_fit.params["diagnosis_PD"]
    )

    observed_se = float(
        observed_fit.bse["diagnosis_PD"]
    )

    if (
        not np.isfinite(observed_se)
        or observed_se <= 0
    ):
        return None

    observed_t = observed_beta / observed_se

    # --------------------------------------------------------
    # Reduced model without diagnosis
    # --------------------------------------------------------

    reduced_design = design.drop(
        columns=["diagnosis_PD"]
    )

    reduced_fit = sm.OLS(
        log_values,
        reduced_design
    ).fit()

    fitted_reduced = np.asarray(
        reduced_fit.fittedvalues
    )

    residuals = np.asarray(
        reduced_fit.resid
    )

    # --------------------------------------------------------
    # Permutation loop
    # --------------------------------------------------------

    permutation_statistics = np.empty(
        N_PERMUTATIONS
    )

    for i in range(N_PERMUTATIONS):

        permuted_values = (
            fitted_reduced
            + rng.permutation(residuals)
        )

        fit = sm.OLS(
            permuted_values,
            design
        ).fit(cov_type="HC3")

        beta = float(
            fit.params["diagnosis_PD"]
        )

        se = float(
            fit.bse["diagnosis_PD"]
        )

        if (
            not np.isfinite(se)
            or se <= 0
        ):

            permutation_statistics[i] = np.nan

        else:

            permutation_statistics[i] = (
                beta / se
            )

    valid_statistics = (
        permutation_statistics[
            np.isfinite(permutation_statistics)
        ]
    )

    successful = len(valid_statistics)

    if successful < 0.99 * N_PERMUTATIONS:

        raise RuntimeError(
            f"Too many failed permutations: {feature}"
        )

    # --------------------------------------------------------
    # Two-sided empirical p-value
    # --------------------------------------------------------

    p_value = (
        1 + np.sum(
            np.abs(valid_statistics)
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

        "permutation_p": p_value,

        "permutations_requested": N_PERMUTATIONS,

        "permutations_successful": successful,

    }


# ============================================================
# MULTIPLE TESTING CORRECTION
# ============================================================

def apply_fdr(results):

    results = results.copy()

    results["fdr_q"] = multipletests(
        results["permutation_p"].to_numpy(),
        method="fdr_bh"
    )[1]

    results["fdr_significant"] = (
        results["fdr_q"] < 0.05
    )

    return results


# ============================================================
# RUN ONE COHORT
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
                "permutation_p",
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

    print("NEURAVIA MRI PERMUTATION ANALYSIS")

    print("Loading dataset...")

    source = pd.read_csv(INPUT)

    validate_input(source)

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

    print(
        "Full PD/NORMAL:",
        int(full["diagnosis_PD"].sum()),
        "/",
        int((full["diagnosis_PD"] == 0).sum())
    )

    print(
        "QC PD/NORMAL:",
        int(qc["diagnosis_PD"].sum()),
        "/",
        int((qc["diagnosis_PD"] == 0).sum())
    )

    if len(full) != 43 or len(qc) != 41:

        raise RuntimeError(
            "Unexpected cohort size. "
            "Check the input dataset before proceeding."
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
        [
            full_results,
            qc_results
        ],
        ignore_index=True
    )

    combined_path = (
        OUTPUT / "combined_permutation_results.csv"
    )

    combined.to_csv(
        combined_path,
        index=False
    )

    print("\n" + "=" * 65)

    print("PERMUTATION ANALYSIS COMPLETED")

    print("=" * 65)

    print("Full cohort regions:", len(full_results))

    print("QC cohort regions:", len(qc_results))

    print("Total regional analyses:", len(combined))

    print("Output directory:", OUTPUT)


if __name__ == "__main__":

    main()
