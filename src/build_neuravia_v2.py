from pathlib import Path
import pandas as pd

from project_config import RAW_DATA_DIR

SOURCE = RAW_DATA_DIR

INPUT = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

OUTPUT = Path(
    "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

KEYS = [
    "PATNO",
    "BASELINE_MONTH",
    "BASELINE_EVENT_ID"
]

FILES = {
    "PART_I": (
        "MDS-UPDRS_Part_I_24Nov2026.csv",
        ["NP1RTOT"]
    ),
    "PART_I_PATIENT": (
        "MDS-UPDRS_Part_I_Patient_Questionnaire_24Nov2026.csv",
        ["NP1PTOT"]
    ),
    "PART_II": (
        "MDS_UPDRS_Part_II__Patient_Questionnaire_24Nov2026.csv",
        ["NP2PTOT"]
    ),
    "PART_IV": (
        "MDS-UPDRS_Part_IV__Motor_Complications_24Nov2026.csv",
        ["NP4TOT"]
    ),
    "EPWORTH": (
        "Epworth_Sleepiness_Scale_24Nov2026.csv",
        [f"ESS{i}" for i in range(1, 9)]
    )
}

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. "
        "Refusing to overwrite an existing dataset."
    )

print("=" * 70)
print("BUILDING NEURAVIA V2 LONGITUDINAL DATASET")
print("=" * 70)

df = pd.read_csv(INPUT)

df["PATNO"] = df["PATNO"].astype(str).str.strip()

df["BASELINE_MONTH"] = pd.to_datetime(
    df["BASELINE_MONTH"]
).dt.to_period("M")

df["BASELINE_EVENT_ID"] = (
    df["BASELINE_EVENT_ID"].astype(str).str.strip()
)

if df.duplicated(KEYS).any():
    raise ValueError("Duplicate baseline keys in original dataset.")

print("Original rows:", len(df))
print("Original participants:", df["PATNO"].nunique())

for name, (filename, columns) in FILES.items():

    print(f"\nProcessing {name}...")

    path = SOURCE / filename

    source = pd.read_csv(path, low_memory=False)

    source["PATNO"] = (
        source["PATNO"].astype(str).str.strip()
    )

    source["EVENT_ID"] = (
        source["EVENT_ID"].astype(str).str.strip()
    )

    source["BASELINE_MONTH"] = pd.to_datetime(
        source["INFODT"],
        format="%m/%Y",
        errors="coerce"
    ).dt.to_period("M")

    source["BASELINE_EVENT_ID"] = source["EVENT_ID"]

    source = source[
        KEYS + columns
    ].copy()

    # Restrict source rows to the longitudinal cohort.
    relevant = source.merge(
        df[KEYS].drop_duplicates(),
        on=KEYS,
        how="inner"
    )

    duplicate_count = relevant.duplicated(KEYS).sum()

    if duplicate_count:
        raise ValueError(
            f"{name}: {duplicate_count} duplicate exact-event "
            "records found. Resolve them before merging."
        )

    # Convert feature columns to numeric values.
    for col in columns:
        relevant[col] = pd.to_numeric(
            relevant[col],
            errors="coerce"
        )

    if name == "EPWORTH":
        relevant["ESS_TOTAL"] = relevant[columns].sum(
            axis=1,
            min_count=len(columns)
        )

        selected_columns = ["ESS_TOTAL"]

    else:
        selected_columns = columns

    features = relevant[
        KEYS + selected_columns
    ].copy()

    before = len(df)

    df = df.merge(
        features,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    if len(df) != before:
        raise ValueError(
            f"{name}: row count changed during merge."
        )

    print("Matched source records:", len(relevant))

    for col in selected_columns:
        count = df[col].notna().sum()

        print(
            f"{col}: {count}/{len(df)} "
            f"({count / len(df) * 100:.2f}%)"
        )

# Preserve month in a readable CSV format.
df["BASELINE_MONTH"] = (
    df["BASELINE_MONTH"].astype(str)
)

# Final integrity checks.
assert len(df) == 1804
assert df["PATNO"].nunique() == 758
assert not df.duplicated(KEYS).any()

new_features = [
    "NP1RTOT",
    "NP1PTOT",
    "NP2PTOT",
    "NP4TOT",
    "ESS_TOTAL"
]

print("\n" + "=" * 70)
print("FINAL V2 DATASET")
print("=" * 70)

print("Rows:", len(df))
print("Participants:", df["PATNO"].nunique())
print("Columns:", len(df.columns))

print("\nNew feature missing values:")

for col in new_features:
    print(f"{col}: {df[col].isna().sum()}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)
print("V2 DATASET BUILD COMPLETE")
