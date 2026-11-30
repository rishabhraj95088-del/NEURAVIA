from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, spearmanr
import statsmodels.api as sm


ROOT = Path.cwd()

INPUT = ROOT / "dataset/processed/imaging/mri/features/neurocon_mri_features.csv"
OUTPUT = ROOT / "reports/neurocon_mri_analysis"
PLOTS = OUTPUT / "plots"

QC_THRESHOLD = 0.70
MIN_GROUP_SIZE = 2

OUTPUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg false discovery rate correction."""
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)

    valid = np.isfinite(p)
    if not valid.any():
        return result

    values = p[valid]
    n = len(values)
    order = np.argsort(values)
    ranked = values[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    corrected = np.empty(n)
    corrected[order] = adjusted
    result[valid] = corrected

    return result


def compare_groups(df, features, analysis_name):
    """PD versus control comparison using Mann-Whitney U."""
    pd_group = df[df["diagnosis"] == "PD"]
    control_group = df[df["diagnosis"] == "NORMAL"]

    results = []

    for feature in features:
        x = pd.to_numeric(
            pd_group[feature], errors="coerce"
        ).dropna().to_numpy()

        y = pd.to_numeric(
            control_group[feature], errors="coerce"
        ).dropna().to_numpy()

        if len(x) < MIN_GROUP_SIZE or len(y) < MIN_GROUP_SIZE:
            continue

        test = mannwhitneyu(x, y, alternative="two-sided")

        results.append({
            "feature": feature,
            "PD_n": len(x),
            "control_n": len(y),
            "PD_mean": np.mean(x),
            "control_mean": np.mean(y),
            "PD_median": np.median(x),
            "control_median": np.median(y),
            "mean_difference_PD_minus_control": np.mean(x) - np.mean(y),
            "mann_whitney_U": test.statistic,
            "p_value": test.pvalue,
            "rank_biserial_effect": (
                2 * test.statistic / (len(x) * len(y))
            ) - 1,
        })

    stats = pd.DataFrame(results)

    if not stats.empty:
        stats["FDR_adjusted_p"] = benjamini_hochberg(
            stats["p_value"]
        )
        stats = stats.sort_values("FDR_adjusted_p")

    stats.to_csv(
        OUTPUT / f"{analysis_name}.csv",
        index=False
    )

    return stats


def adjusted_regression(df, features):
    """
    OLS regression with HC3 robust standard errors.

    Outcome: raw regional volume.
    Predictors: diagnosis, age, sex and ICV.
    Diagnosis coefficient estimates the adjusted PD-control difference.
    """
    results = []

    work = df.copy()

    work["diagnosis_PD"] = (work["diagnosis"] == "PD").astype(int)
    work["sex_M"] = (work["sex"].astype(str).str.upper() == "M").astype(int)

    for column in ["age", "ICV_mm3"]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
        std = work[column].std()

        if pd.isna(std) or std == 0:
            raise ValueError(f"Cannot standardize {column}")

        work[column + "_z"] = (
            work[column] - work[column].mean()
        ) / std

    for feature in features:
        columns = [
            feature,
            "diagnosis_PD",
            "age_z",
            "sex_M",
            "ICV_mm3_z",
        ]

        data = work[columns].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if len(data) < 15 or data["diagnosis_PD"].nunique() < 2:
            continue

        X = data[
            ["diagnosis_PD", "age_z", "sex_M", "ICV_mm3_z"]
        ]
        X = sm.add_constant(X)

        try:
            model = sm.OLS(data[feature], X).fit(cov_type="HC3")

            ci = model.conf_int().loc["diagnosis_PD"]

            results.append({
                "feature": feature,
                "n": len(data),
                "adjusted_PD_minus_control_beta_mm3":
                    model.params["diagnosis_PD"],
                "robust_SE": model.bse["diagnosis_PD"],
                "CI_95_lower": ci.iloc[0],
                "CI_95_upper": ci.iloc[1],
                "p_value": model.pvalues["diagnosis_PD"],
                "R_squared": model.rsquared,
            })

        except Exception as exc:
            warnings.warn(f"Regression failed for {feature}: {exc}")

    stats = pd.DataFrame(results)

    if not stats.empty:
        stats["FDR_adjusted_p"] = benjamini_hochberg(
            stats["p_value"]
        )
        stats = stats.sort_values("FDR_adjusted_p")

    stats.to_csv(
        OUTPUT / "adjusted_regression.csv",
        index=False
    )

    return stats


def clinical_correlations(df, features):
    """Spearman correlations within PD participants only."""
    pd_group = df[df["diagnosis"] == "PD"].copy()

    clinical_variables = [
        "UPDRS_motor_ON",
        "UPDRS_motor_OFF",
        "H_Y_stage",
    ]

    results = []

    for clinical in clinical_variables:
        for feature in features:
            x = pd.to_numeric(
                pd_group[feature], errors="coerce"
            )
            y = pd.to_numeric(
                pd_group[clinical], errors="coerce"
            )

            valid = x.notna() & y.notna()
            x = x[valid]
            y = y[valid]

            if len(x) < 5 or x.nunique() < 2 or y.nunique() < 2:
                continue

            rho, p_value = spearmanr(x, y)

            results.append({
                "clinical_measure": clinical,
                "MRI_feature": feature,
                "n": len(x),
                "spearman_rho": rho,
                "p_value": p_value,
            })

    stats = pd.DataFrame(results)

    if not stats.empty:
        stats["FDR_adjusted_p"] = benjamini_hochberg(
            stats["p_value"]
        )
        stats = stats.sort_values("FDR_adjusted_p")

    stats.to_csv(
        OUTPUT / "clinical_correlations.csv",
        index=False
    )

    return stats


def create_plots(df, features, group_stats, correlations):
    """Generate exploratory research figures."""
    pd_group = df[df["diagnosis"] == "PD"]
    control_group = df[df["diagnosis"] == "NORMAL"]

    # Individual regional boxplots.
    for feature in features:
        x = pd.to_numeric(
            pd_group[feature], errors="coerce"
        ).dropna()

        y = pd.to_numeric(
            control_group[feature], errors="coerce"
        ).dropna()

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.boxplot(
            [x, y],
            tick_labels=["Parkinson's", "Controls"],
            showmeans=True
        )

        ax.set_title(feature.replace("_icv_percent", "").replace("_", " ").title())
        ax.set_ylabel("Volume (% of ICV)")
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(PLOTS / f"{feature}.png", dpi=200)
        plt.close(fig)

    # Group mean difference plot.
    if not group_stats.empty:
        summary = group_stats.sort_values(
            "mean_difference_PD_minus_control"
        )

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.barh(
            summary["feature"].str.replace(
                "_icv_percent", "", regex=False
            ),
            summary["mean_difference_PD_minus_control"]
        )

        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Mean difference: PD minus controls (% ICV)")
        ax.set_title("Exploratory MRI regional volume differences")
        ax.grid(axis="x", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            OUTPUT / "regional_mean_differences.png",
            dpi=200
        )
        plt.close(fig)

    # Clinical correlation heatmap.
    if not correlations.empty:
        matrix = correlations.pivot(
            index="MRI_feature",
            columns="clinical_measure",
            values="spearman_rho"
        )

        fig, ax = plt.subplots(figsize=(9, 8))

        image = ax.imshow(
            matrix,
            aspect="auto",
            vmin=-1,
            vmax=1,
            cmap="coolwarm"
        )

        ax.set_xticks(range(len(matrix.columns)))
        ax.set_xticklabels(matrix.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(matrix.index)))
        ax.set_yticklabels(matrix.index)

        ax.set_title("MRI and clinical severity Spearman correlations")
        fig.colorbar(image, ax=ax, label="Spearman correlation")

        fig.tight_layout()
        fig.savefig(
            OUTPUT / "clinical_correlation_heatmap.png",
            dpi=200
        )
        plt.close(fig)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Feature dataset missing: {INPUT}")

    df = pd.read_csv(INPUT)
    df = df[df["diagnosis"].isin(["PD", "NORMAL"])].copy()

    if df["subject_id"].duplicated().any():
        raise ValueError("Duplicate subject IDs detected.")

    # Numeric feature definitions.
    normalized_features = [
        c for c in df.columns if c.endswith("_icv_percent")
    ]

    raw_features = [
        c for c in df.columns
        if c.endswith("_mm3") and c != "ICV_mm3"
    ]

    if not normalized_features or not raw_features:
        raise ValueError("Expected MRI regional features were not found.")

    print("\n===== NEUROCON MRI ANALYSIS =====")
    print("Participants:", len(df))
    print(df["diagnosis"].value_counts().to_string())
    print("Normalized features:", len(normalized_features))
    print("Raw regional volume features:", len(raw_features))

    # Demographics.
    demographics = df.groupby("diagnosis").agg(
        participants=("subject_id", "count"),
        age_mean=("age", "mean"),
        age_std=("age", "std"),
        ICV_mean=("ICV_mm3", "mean"),
        ICV_std=("ICV_mm3", "std"),
    )

    demographics.to_csv(OUTPUT / "demographic_summary.csv")

    print("\n===== DEMOGRAPHICS =====")
    print(demographics.round(2).to_string())
    print("\nSex distribution:")
    print(pd.crosstab(df["diagnosis"], df["sex"]).to_string())

    # A: Unadjusted group comparisons.
    print("\n===== A. PD VS CONTROL COMPARISONS =====")
    group_stats = compare_groups(
        df,
        normalized_features,
        "regional_statistics"
    )
    print(group_stats.round(5).to_string(index=False))

    # B: Adjusted regression.
    print("\n===== B. AGE, SEX AND ICV-ADJUSTED REGRESSION =====")
    regression_stats = adjusted_regression(df, raw_features)

    if not regression_stats.empty:
        print(regression_stats.round(5).to_string(index=False))

    # C: Clinical correlations within PD.
    print("\n===== C. CLINICAL CORRELATIONS (PD ONLY) =====")
    correlation_stats = clinical_correlations(
        df,
        normalized_features
    )

    if not correlation_stats.empty:
        print(correlation_stats.round(5).to_string(index=False))

    # D: QC sensitivity analysis.
    print("\n===== D. QC SENSITIVITY ANALYSIS =====")

    qc_column = "qc_general_grey_matter"

    if qc_column not in df.columns:
        raise ValueError(f"Missing QC column: {qc_column}")

    excluded = df[df[qc_column] < QC_THRESHOLD].copy()
    filtered = df[df[qc_column] >= QC_THRESHOLD].copy()

    print("QC threshold:", QC_THRESHOLD)
    print("Excluded participants:", len(excluded))
    print("Remaining participants:", len(filtered))

    if not excluded.empty:
        print(
            excluded[
                ["subject_id", "diagnosis", qc_column]
            ].to_string(index=False)
        )

    sensitivity_stats = compare_groups(
        filtered,
        normalized_features,
        "qc_sensitivity_statistics"
    )

    # E: Figures and report.
    create_plots(
        df,
        normalized_features,
        group_stats,
        correlation_stats
    )

    summary = [
        "NEUROCON MRI EXPLORATORY ANALYSIS",
        "=================================",
        f"Total participants: {len(df)}",
        f"PD participants: {(df['diagnosis'] == 'PD').sum()}",
        f"Controls: {(df['diagnosis'] == 'NORMAL').sum()}",
        f"Normalized features: {len(normalized_features)}",
        f"Raw regional features: {len(raw_features)}",
        f"QC threshold: {QC_THRESHOLD}",
        f"QC exclusions: {len(excluded)}",
        "",
        "Statistical methods:",
        "- Mann-Whitney U for unadjusted group comparisons",
        "- Rank-biserial effect size",
        "- OLS with HC3 robust standard errors",
        "- Age, sex and ICV adjustment for raw regional volumes",
        "- Spearman correlations within PD participants",
        "- Benjamini-Hochberg FDR correction",
        "- QC sensitivity analysis",
        "",
        "These analyses are exploratory and are not clinically validated.",
        "SynthSeg --fast was used for segmentation.",
    ]

    (OUTPUT / "analysis_summary.txt").write_text(
        "\n".join(summary) + "\n"
    )

    print("\n===== ANALYSIS COMPLETE =====")
    print("Output directory:", OUTPUT)
    print("Group statistics:", OUTPUT / "regional_statistics.csv")
    print("Adjusted regression:", OUTPUT / "adjusted_regression.csv")
    print("Clinical correlations:", OUTPUT / "clinical_correlations.csv")
    print("QC sensitivity:", OUTPUT / "qc_sensitivity_statistics.csv")
    print("Figures:", PLOTS)


if __name__ == "__main__":
    main()
