from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import shapiro
from statsmodels.stats.diagnostic import het_breuschpagan

ROOT = Path.cwd()
INPUT = ROOT / "dataset/processed/imaging/mri/features/neurocon_mri_features.csv"
OUTPUT = ROOT / "reports/neurocon_mri_analysis/robustness"
OUTPUT.mkdir(parents=True, exist_ok=True)

QC_THRESHOLD = 0.70
BOOTSTRAP_REPS = 2000
RANDOM_SEED = 20261129

rng = np.random.default_rng(RANDOM_SEED)


def fdr_bh(values):
    p = np.asarray(values, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.isfinite(p)

    if not valid.any():
        return result

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * len(pv) / np.arange(1, len(pv) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    corrected = np.empty(len(pv))
    corrected[order] = np.clip(adjusted, 0, 1)
    result[valid] = corrected
    return result


def prepare_design(data, allometric=False):
    work = data.copy()

    work["diagnosis_PD"] = (work["diagnosis"] == "PD").astype(int)
    work["sex_M"] = (
        work["sex"].astype(str).str.upper() == "M"
    ).astype(int)

    age = pd.to_numeric(work["age"], errors="coerce")
    icv = pd.to_numeric(work["ICV_mm3"], errors="coerce")

    if allometric:
        if (icv <= 0).any():
            raise ValueError("ICV must be positive for log transformation.")
        icv = np.log(icv)

    age_sd = age.std()
    icv_sd = icv.std()

    if age_sd == 0 or icv_sd == 0:
        raise ValueError("A covariate has zero variance.")

    work["age_scaled"] = (age - age.mean()) / age_sd
    work["icv_scaled"] = (icv - icv.mean()) / icv_sd

    X = work[
        ["diagnosis_PD", "age_scaled", "sex_M", "icv_scaled"]
    ].astype(float)

    X = sm.add_constant(X, has_constant="add")
    return X


def bootstrap_beta(X, y, diagnosis, reps=BOOTSTRAP_REPS):
    """Stratified participant bootstrap, preserving group sizes."""
    pd_idx = np.flatnonzero(diagnosis == 1)
    control_idx = np.flatnonzero(diagnosis == 0)

    if len(pd_idx) < 2 or len(control_idx) < 2:
        return np.nan, np.nan

    values = []

    for _ in range(reps):
        sampled = np.concatenate([
            rng.choice(pd_idx, size=len(pd_idx), replace=True),
            rng.choice(
                control_idx, size=len(control_idx), replace=True
            ),
        ])

        xb = X[sampled]
        yb = y[sampled]

        try:
            beta = np.linalg.lstsq(xb, yb, rcond=None)[0][1]
            if np.isfinite(beta):
                values.append(beta)
        except np.linalg.LinAlgError:
            continue

    if len(values) < reps * 0.8:
        warnings.warn(
            f"Only {len(values)} successful bootstrap samples "
            f"out of {reps}."
        )

    if not values:
        return np.nan, np.nan

    return tuple(np.percentile(values, [2.5, 97.5]))


def analyze_model(df, feature, allometric=False):
    columns = [feature, "diagnosis", "age", "sex", "ICV_mm3"]
    data = df[columns].copy()

    data[feature] = pd.to_numeric(data[feature], errors="coerce")
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["ICV_mm3"] = pd.to_numeric(data["ICV_mm3"], errors="coerce")
    data = data.dropna()

    data = data[data["diagnosis"].isin(["PD", "NORMAL"])].copy()

    if allometric:
        data = data[(data[feature] > 0) & (data["ICV_mm3"] > 0)]

    if len(data) < 15 or data["diagnosis"].nunique() != 2:
        return None

    X_df = prepare_design(data, allometric=allometric)
    y = data[feature].to_numpy(dtype=float)

    if allometric:
        y = np.log(y)

    X = X_df.to_numpy(dtype=float)
    diagnosis = X_df["diagnosis_PD"].to_numpy(dtype=int)

    ordinary = sm.OLS(y, X_df).fit()
    robust = ordinary.get_robustcov_results(cov_type="HC3")

    beta = float(ordinary.params["diagnosis_PD"])
    ci = robust.conf_int()
    beta_position = list(X_df.columns).index("diagnosis_PD")

    hc3_lower = float(ci[beta_position, 0])
    hc3_upper = float(ci[beta_position, 1])
    p_value = float(robust.pvalues[beta_position])

    boot_lower, boot_upper = bootstrap_beta(
        X, y, diagnosis
    )

    if allometric:
        estimate = 100 * (np.exp(beta) - 1)
        bootstrap_lower = 100 * (np.exp(boot_lower) - 1)
        bootstrap_upper = 100 * (np.exp(boot_upper) - 1)
        hc3_lower_pct = 100 * (np.exp(hc3_lower) - 1)
        hc3_upper_pct = 100 * (np.exp(hc3_upper) - 1)
        effect_name = "adjusted_percent_difference"
    else:
        estimate = beta
        bootstrap_lower = boot_lower
        bootstrap_upper = boot_upper
        hc3_lower_pct = hc3_lower
        hc3_upper_pct = hc3_upper
        effect_name = "adjusted_difference_mm3"

    return {
        "feature": feature,
        "model": "allometric_log_volume" if allometric
                 else "raw_volume_ICV_adjusted",
        "n": len(data),
        "PD_n": int((diagnosis == 1).sum()),
        "control_n": int((diagnosis == 0).sum()),
        effect_name: estimate,
        "HC3_CI_lower": hc3_lower_pct,
        "HC3_CI_upper": hc3_upper_pct,
        "p_value_HC3": p_value,
        "bootstrap_CI_lower": bootstrap_lower,
        "bootstrap_CI_upper": bootstrap_upper,
        "bootstrap_successful_replicates": BOOTSTRAP_REPS,
        "R_squared": float(ordinary.rsquared),
    }


def residual_diagnostics(df, feature):
    data = df[
        ["subject_id", feature, "diagnosis", "age", "sex", "ICV_mm3"]
    ].copy()

    for col in [feature, "age", "ICV_mm3"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()
    data = data[data["diagnosis"].isin(["PD", "NORMAL"])]

    if len(data) < 15 or data["diagnosis"].nunique() != 2:
        return None

    X = prepare_design(data)
    model = sm.OLS(data[feature], X).fit()
    influence = model.get_influence()

    residuals = model.resid
    cooks = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    studentized = influence.resid_studentized_internal

    try:
        shapiro_p = float(shapiro(residuals).pvalue)
    except Exception:
        shapiro_p = np.nan

    try:
        bp = het_breuschpagan(residuals, X)
        bp_p = float(bp[1])
    except Exception:
        bp_p = np.nan

    return {
        "feature": feature,
        "n": len(data),
        "shapiro_residual_p": shapiro_p,
        "breusch_pagan_p": bp_p,
        "max_cooks_distance": float(np.max(cooks)),
        "participants_cooks_gt_4_over_n": int(
            np.sum(cooks > 4 / len(data))
        ),
        "max_absolute_studentized_residual": float(
            np.max(np.abs(studentized))
        ),
        "max_leverage": float(np.max(leverage)),
        "high_leverage_count_gt_2p_over_n": int(
            np.sum(leverage > 2 * X.shape[1] / len(data))
        ),
        "highest_cook_subject_id": str(
            data.iloc[int(np.argmax(cooks))]["subject_id"]
        ),
        "influential_subject_ids": ";".join(
            data.iloc[np.flatnonzero(cooks > 4 / len(data))]
            ["subject_id"].astype(str).tolist()
        ),
    }


def main():
    print("Loading Neurocon MRI dataset...")
    df = pd.read_csv(INPUT)

    features = [
        col for col in df.columns
        if col.endswith("_mm3") and col != "ICV_mm3"
    ]

    if not features:
        raise ValueError("No regional *_mm3 features found.")

    print("Participants:", len(df))
    print("Regional features:", len(features))
    print("Bootstrap repetitions:", BOOTSTRAP_REPS)

    primary_results = []
    qc_results = []
    diagnostic_results = []

    qc = pd.to_numeric(
        df["qc_general_grey_matter"], errors="coerce"
    )
    filtered = df[qc >= QC_THRESHOLD].copy()

    for index, feature in enumerate(features, start=1):
        print(f"[{index}/{len(features)}] {feature}")

        for allometric in [False, True]:
            result = analyze_model(
                df, feature, allometric=allometric
            )
            if result:
                primary_results.append(result)

            qc_result = analyze_model(
                filtered, feature, allometric=allometric
            )
            if qc_result:
                qc_results.append(qc_result)

        diagnostic = residual_diagnostics(df, feature)
        if diagnostic:
            diagnostic_results.append(diagnostic)

    primary = pd.DataFrame(primary_results)
    sensitivity = pd.DataFrame(qc_results)
    diagnostics = pd.DataFrame(diagnostic_results)

    if not primary.empty:
        primary["FDR_adjusted_p"] = fdr_bh(
            primary["p_value_HC3"]
        )
        primary.to_csv(
            OUTPUT / "primary_models_bootstrap.csv", index=False
        )

    if not sensitivity.empty:
        sensitivity["FDR_adjusted_p"] = fdr_bh(
            sensitivity["p_value_HC3"]
        )
        sensitivity.to_csv(
            OUTPUT / "qc_sensitivity_models_bootstrap.csv",
            index=False
        )

    diagnostics.to_csv(
        OUTPUT / "residual_influence_diagnostics.csv",
        index=False
    )

    print("\n===== COMPLETED =====")
    print("QC threshold:", QC_THRESHOLD)
    print("Excluded for QC:", len(df) - len(filtered))
    print("Remaining after QC:", len(filtered))
    print("Primary model rows:", len(primary))
    print("QC sensitivity rows:", len(sensitivity))
    print("Diagnostic rows:", len(diagnostics))
    print("Output directory:", OUTPUT)

    if not primary.empty:
        print("\nPrimary FDR-significant rows:",
              int((primary["FDR_adjusted_p"] < 0.05).sum()))

    if not sensitivity.empty:
        print("QC sensitivity FDR-significant rows:",
              int((sensitivity["FDR_adjusted_p"] < 0.05).sum()))


if __name__ == "__main__":
    main()
