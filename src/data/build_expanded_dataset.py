
from pathlib import Path
import pandas as pd
from project_config import RAW_DATA_DIR

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DOWNLOADS = RAW_DATA_DIR

INPUT = ROOT / "dataset/processed/neuravia_clinical_dataset.csv"

OUTPUT = (
    ROOT
    / "dataset/processed/neuravia_clinical_dataset_expanded_v1.csv"
)

AUDIT_OUTPUT = (
    ROOT
    / "dataset/processed/expanded_dataset_audit_v1.csv"
)

# Never overwrite existing outputs.
if OUTPUT.exists() or AUDIT_OUTPUT.exists():
    raise FileExistsError(
        "Expanded dataset output already exists. "
        "Rename the output version before rebuilding."
    )


# --------------------------------------------------
# LOAD ORIGINAL COHORT
# --------------------------------------------------

cohort = pd.read_csv(INPUT)

cohort["PATNO"] = pd.to_numeric(
    cohort["PATNO"], errors="coerce"
)

cohort["BASELINE_DATE"] = pd.to_datetime(
    cohort["BASELINE_DATE"], errors="coerce"
)

assert cohort["PATNO"].notna().all()
assert cohort["BASELINE_DATE"].notna().all()
assert cohort["PATNO"].is_unique

cohort["BASELINE_MONTH"] = (
    cohort["BASELINE_DATE"].dt.to_period("M")
)

print("Original participants:", len(cohort))


# --------------------------------------------------
# STRICT BASELINE MATCHING FUNCTION
# --------------------------------------------------

def load_matched_source(filename, value_columns, prefix):

    path = DOWNLOADS / filename

    df = pd.read_csv(path, low_memory=False)

    required = [
        "PATNO",
        "EVENT_ID",
        "INFODT"
    ] + value_columns

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )

    df["PATNO"] = pd.to_numeric(
        df["PATNO"], errors="coerce"
    )

    # Only baseline records.
    df = df[
        df["EVENT_ID"].astype(str).str.strip() == "BL"
    ].copy()

    # Parse source date as MM/YYYY.
    df["SOURCE_MONTH"] = pd.to_datetime(
        df["INFODT"].astype(str).str.strip(),
        format="%m/%Y",
        errors="coerce"
    ).dt.to_period("M")

    # Keep only our original cohort.
    df = df[df["PATNO"].isin(cohort["PATNO"])].copy()

    # Strict participant AND baseline-month matching.
    expected = cohort.set_index(
        "PATNO"
    )["BASELINE_MONTH"]

    df["EXPECTED_MONTH"] = df["PATNO"].map(expected)

    matched = df[
        df["SOURCE_MONTH"].notna()
        & (df["SOURCE_MONTH"] == df["EXPECTED_MONTH"])
    ].copy()

    # No duplicate participant rows allowed.
    if matched["PATNO"].duplicated().any():
        duplicates = matched[
            matched["PATNO"].duplicated(keep=False)
        ]

        raise ValueError(
            f"Duplicate matched participants in {filename}:\n"
            f"{duplicates.to_string(index=False)}"
        )

    result = matched[["PATNO"] + value_columns].copy()

    result = result.rename(
        columns={
            col: f"{prefix}_{col}"
            for col in value_columns
        }
    )

    print(
        f"{prefix}: {len(result)} matched participants"
    )

    return result, len(result)


# --------------------------------------------------
# PART I PATIENT QUESTIONNAIRE
# --------------------------------------------------

part1_patient, part1_count = load_matched_source(
    "MDS-UPDRS_Part_I_Patient_Questionnaire_24Nov2026.csv",
    ["NP1PTOT"],
    "PATIENT"
)


# --------------------------------------------------
# PART IV
# --------------------------------------------------

part4, part4_count = load_matched_source(
    "MDS-UPDRS_Part_IV__Motor_Complications_24Nov2026.csv",
    ["NP4TOT"],
    "PART4"
)


# --------------------------------------------------
# EPWORTH SLEEPINESS SCALE
# --------------------------------------------------

ess_columns = [
    f"ESS{i}" for i in range(1, 9)
]

ess, ess_count = load_matched_source(
    "Epworth_Sleepiness_Scale_24Nov2026.csv",
    ess_columns,
    "EPWORTH"
)

epworth_feature_columns = [
    f"EPWORTH_{col}" for col in ess_columns
]

ess_values = ess[epworth_feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

# Every item must be between 0 and 3.
if (
    ((ess_values < 0) | (ess_values > 3))
    .any()
    .any()
):
    raise ValueError("Invalid Epworth response value.")

if not ess_values.notna().all().all():
    raise ValueError(
        "Incomplete Epworth questionnaire found."
    )

ess["EPWORTH_TOTAL"] = ess_values.sum(
    axis=1,
    min_count=8
)

ess = ess[["PATNO", "EPWORTH_TOTAL"]]


# --------------------------------------------------
# MERGE FEATURES
# --------------------------------------------------

expanded = cohort.drop(
    columns=["BASELINE_MONTH"]
).copy()

for source in [part1_patient, part4, ess]:

    expanded = expanded.merge(
        source,
        on="PATNO",
        how="left",
        validate="one_to_one"
    )


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

assert len(expanded) == len(cohort)
assert expanded["PATNO"].is_unique

assert expanded["TARGET_NP3TOT"].notna().all()
assert expanded["BASELINE_NP3TOT"].notna().all()

assert expanded["EPWORTH_TOTAL"].dropna().between(
    0, 24
).all()

# Preserve the original target and cohort.
assert set(expanded["PATNO"]) == set(cohort["PATNO"])

print("\nEXPANDED DATASET SUMMARY")
print("------------------------")

print("Participants:", len(expanded))

new_features = [
    "PATIENT_NP1PTOT",
    "PART4_NP4TOT",
    "EPWORTH_TOTAL"
]

for col in new_features:

    print(
        f"{col}: "
        f"{expanded[col].notna().sum()}/{len(expanded)} "
        "available"
    )

print("\nMissing values:")
print(expanded[new_features].isna().sum())

# --------------------------------------------------
# SAVE DATASET
# --------------------------------------------------

expanded.to_csv(OUTPUT, index=False)

audit = pd.DataFrame([
    {
        "feature": "PATIENT_NP1PTOT",
        "matched_participants": part1_count
    },
    {
        "feature": "PART4_NP4TOT",
        "matched_participants": part4_count
    },
    {
        "feature": "EPWORTH_TOTAL",
        "matched_participants": ess_count
    }
])

audit.to_csv(AUDIT_OUTPUT, index=False)

print("\nSUCCESS")
print("Expanded dataset:", OUTPUT)
print("Audit report:", AUDIT_OUTPUT)
print("Original dataset was not modified.")
