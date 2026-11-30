from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/mri", tags=["MRI Research"])

ROOT_DIR = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT_DIR
    / "dataset/processed/imaging/mri/features/neurocon_mri_features.csv"
)

RESULT_FILE = (
    ROOT_DIR
    / "reports/neurocon_mri_analysis/final_report/FINAL_SUMMARY.csv"
)

REGION_LABELS = {
    "cerebral_white_matter": "Cerebral White Matter",
    "cerebral_cortex": "Cerebral Cortex",
    "lateral_ventricles": "Lateral Ventricles",
    "inferior_lateral_ventricles": "Inferior Lateral Ventricles",
    "cerebellum_white_matter": "Cerebellum White Matter",
    "cerebellum_cortex": "Cerebellum Cortex",
    "thalamus": "Thalamus",
    "caudate": "Caudate",
    "putamen": "Putamen",
    "pallidum": "Pallidum",
    "hippocampus": "Hippocampus",
    "amygdala": "Amygdala",
    "accumbens": "Accumbens",
    "ventral_dc": "Ventral Diencephalon",
    "3rd_ventricle": "Third Ventricle",
    "4th_ventricle": "Fourth Ventricle",
    "brain-stem": "Brain Stem",
    "csf": "Cerebrospinal Fluid",
}


def load_features():
    if not FEATURE_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="MRI feature dataset is unavailable.",
        )

    try:
        data = pd.read_csv(FEATURE_FILE)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not read MRI feature dataset.",
        )

    required = {
        "diagnosis",
        "subject_id",
        "qc_general_grey_matter",
    }

    if not required.issubset(data.columns):
        raise HTTPException(
            status_code=500,
            detail="MRI dataset is missing required columns.",
        )

    return data


def load_results():
    if not RESULT_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="MRI statistical results are unavailable.",
        )

    try:
        return pd.read_csv(RESULT_FILE)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not read MRI statistical results.",
        )


@router.get("/summary")
def mri_summary():
    data = load_features()
    results = load_results()

    full = data
    qc = data[
        data["qc_general_grey_matter"].notna()
        & (data["qc_general_grey_matter"] >= 0.70)
    ]

    full_pd = int((full["diagnosis"] == "PD").sum())
    full_control = int((full["diagnosis"] == "NORMAL").sum())

    qc_pd = int((qc["diagnosis"] == "PD").sum())
    qc_control = int((qc["diagnosis"] == "NORMAL").sum())

    full_results = results[
        results["cohort"] == "full_cohort"
    ]

    return {
        "status": "success",
        "dataset": "NeuroCon",
        "modality": "T1-weighted structural MRI",
        "full_cohort": {
            "participants": len(full),
            "parkinsons": full_pd,
            "controls": full_control,
        },
        "qc_filtered_cohort": {
            "participants": len(qc),
            "parkinsons": qc_pd,
            "controls": qc_control,
            "quality_threshold": 0.70,
            "quality_metric": "qc_general_grey_matter",
        },
        "analysis": {
            "regions_tested": int(full_results["region"].nunique()),
            "fdr_significant_regions": int(
                full_results[
                    "permutation_FDR_significant"
                ].astype(bool).sum()
            ),
            "permutations": 5000,
            "bootstrap_replicates": 5000,
            "cross_sectional": True,
        },
        "limitations": [
            "Small exploratory cohort.",
            "No region passed FDR correction.",
            "Cross-sectional analysis, not progression prediction.",
            "Not a diagnostic or clinical decision tool.",
        ],
    }


@router.get("/regions")
def mri_regions(
    cohort: str = Query(
        default="full_cohort",
        pattern="^(full_cohort|qc_filtered)$",
    )
):
    results = load_results()

    selected = results[
        results["cohort"] == cohort
    ].copy()

    if selected.empty:
        raise HTTPException(
            status_code=404,
            detail="Requested MRI cohort was not found.",
        )

    output = []

    for _, row in selected.iterrows():
        raw_region = str(row["region"]).replace("_mm3", "")

        output.append({
            "region": raw_region,
            "label": REGION_LABELS.get(
                raw_region,
                raw_region.replace("_", " ").title(),
            ),
            "participants": int(row["participants"]),
            "pd_participants": int(row["PD_n"]),
            "control_participants": int(row["NORMAL_n"]),
            "adjusted_effect_percent": float(
                row["adjusted_allometric_percent_difference"]
            ),
            "permutation_p": float(
                row["freedman_lane_permutation_p"]
            ),
            "permutation_q": float(
                row["permutation_BH_q"]
            ),
            "wild_bootstrap_p": float(
                row["wild_bootstrap_t_p"]
            ),
            "wild_bootstrap_q": float(
                row["wild_bootstrap_BH_q"]
            ),
            "fdr_significant": bool(
                row["permutation_FDR_significant"]
            ),
        })

    return {
        "status": "success",
        "cohort": cohort,
        "regions": output,
    }
