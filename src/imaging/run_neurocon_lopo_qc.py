from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path.cwd()

INPUT = ROOT / "dataset/processed/imaging/mri/features/neurocon_mri_features.csv"
OUTPUT = ROOT / "reports/neurocon_mri_analysis/robustness/lopo"

OUTPUT.mkdir(parents=True, exist_ok=True)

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


def prepare_data(df, feature, allometric=False):
    columns = [
        "subject_id", feature, "diagnosis",
        "age", "sex", "ICV_mm3"
    ]

    data = df[columns].copy()

    for col in [feature, "age", "ICV_mm3"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()
    data = data[data["diagnosis"].isin(["PD", "NORMAL"])]

    if allometric:
        data = data[
            (data[feature] > 0) & (data["ICV_mm3"] > 0)
        ]

    return data.reset_index(drop=True)


def fit_effect(data, feature, allometric=False):
    if len(data) < 15 or data["diagnosis"].nunique() != 2:
        return np.nan

    work = data.copy()

    work["diagnosis_PD"] = (
        work["diagnosis"] == "PD"
    ).astype(int)

    work["sex_M"] = (
        work["sex"].astype(str).str.upper() == "M"
    ).astype(int)

    age = work["age"].astype(float)
    icv = work["ICV_mm3"].astype(float)

    if allometric:
        if (icv <= 0).any() or (work[feature] <= 0).any():
            return np.nan
        icv = np.log(icv)

    if age.std() == 0 or icv.std() == 0:
        return np.nan

    work["age_scaled"] = (
        age - age.mean()
    ) / age.std()

    work["icv_scaled"] = (
        icv - icv.mean()
    ) / icv.std()

    X = work[
        ["diagnosis_PD", "age_scaled", "sex_M", "icv_scaled"]
    ].astype(float)

    X = sm.add_constant(X, has_constant="add")

    y = work[feature].to_numpy(dtype=float)

    if allometric:
        y = np.log(y)

    try:
        model = sm.OLS(y, X).fit()
        beta = float(model.params["diagnosis_PD"])

        if allometric:
            return float(100 * (np.exp(beta) - 1))

        return beta

    except (ValueError, np.linalg.LinAlgError):
        return np.nan


def run_lopo(df, feature, allometric=False):
    data = prepare_data(df, feature, allometric)

    if len(data) < 15 or data["diagnosis"].nunique() != 2:
        return []

    full_effect = fit_effect(data, feature, allometric)

    results = []

    for _, participant in data.iterrows():
        reduced = data[
            data["subject_id"] != participant["subject_id"]
        ].copy()

        loo_effect = fit_effect(
            reduced, feature, allometric
        )

        change = (
            loo_effect - full_effect
            if np.isfinite(loo_effect)
            else np.nan
        )

        if (
            np.isfinite(loo_effect)
            and np.isfinite(full_effect)
        ):
            direction_reversed = (
                full_effect != 0
                and loo_effect != 0
                and np.sign(full_effect) != np.sign(loo_effect)
            )
        else:
            direction_reversed = False

        relative_change = (
            abs(change) / abs(full_effect) * 100
            if np.isfinite(change) and full_effect != 0
            else np.nan
        )

        results.append({
            "feature": feature,
            "model": (
                "allometric_log_volume"
                if allometric
                else "raw_volume_ICV_adjusted"
            ),
            "excluded_subject_id": participant["subject_id"],
            "excluded_diagnosis": participant["diagnosis"],
            "full_cohort_n": len(data),
            "full_cohort_effect": full_effect,
            "lopo_effect": loo_effect,
            "absolute_effect_change": change,
            "relative_effect_change_percent": relative_change,
            "direction_reversed": direction_reversed,
        })

    return results


def main():
    print("Loading Neurocon MRI features...")

    df = pd.read_csv(INPUT)

    qc_column = "qc_general_grey_matter"

    if qc_column not in df.columns:
        raise ValueError(f"Missing QC column: {qc_column}")

    df[qc_column] = pd.to_numeric(
        df[qc_column], errors="coerce"
    )

    original_n = len(df)

    df = df[
        df[qc_column] >= QC_THRESHOLD
    ].copy()

    print("Original participants:", original_n)
    print("QC threshold:", QC_THRESHOLD)
    print("Excluded participants:", original_n - len(df))
    print("Participants after QC:", len(df))
    print("Regions:", len(REGIONS))

    all_results = []

    for feature in REGIONS:
        print("Processing:", feature)

        if feature not in df.columns:
            print("WARNING: Missing feature:", feature)
            continue

        for allometric in [False, True]:
            all_results.extend(
                run_lopo(df, feature, allometric)
            )

    results = pd.DataFrame(all_results)

    if results.empty:
        raise RuntimeError("No LOPO results were generated.")

    output_file = OUTPUT / "lopo_all_results.csv"
    results.to_csv(output_file, index=False)

    summary = (
        results.groupby(["feature", "model"])
        .agg(
            full_cohort_effect=("full_cohort_effect", "first"),
            mean_absolute_change=("absolute_effect_change", lambda x: x.abs().mean()),
            maximum_absolute_change=("absolute_effect_change", lambda x: x.abs().max()),
            maximum_relative_change_pct=("relative_effect_change_percent", "max"),
            direction_reversals=("direction_reversed", "sum"),
            participants_tested=("excluded_subject_id", "nunique"),
        )
        .reset_index()
    )

    summary_file = OUTPUT / "lopo_summary.csv"
    summary.to_csv(summary_file, index=False)

    print("\n===== LOPO COMPLETED =====")
    print("Total model fits:", len(results))
    print("Expected maximum:", len(REGIONS) * 2 * len(df))
    print("Direction reversals:", int(results["direction_reversed"].sum()))
    print("Results:", output_file)
    print("Summary:", summary_file)

    print("\nLargest relative effect changes:")
    print(
        summary.sort_values(
            "maximum_relative_change_pct",
            ascending=False
        ).head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
