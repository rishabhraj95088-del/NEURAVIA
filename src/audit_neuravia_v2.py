import pandas as pd
import numpy as np

V1 = pd.read_csv(
    "dataset/processed/neuravia_longitudinal_dataset_v1.csv"
)

V2 = pd.read_csv(
    "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
)

print("=" * 70)
print("NEURAVIA V2 DATASET INTEGRITY AUDIT")
print("=" * 70)

# 1. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("V1:", V1.shape)
print("V2:", V2.shape)

assert len(V1) == len(V2), "Row count changed"
assert V2["PATNO"].nunique() == 758

# 2. Duplicate checks
print("\n2. DUPLICATE CHECKS")

keys = [
    "PATNO",
    "BASELINE_MONTH",
    "BASELINE_EVENT_ID"
]

duplicates = V2.duplicated(keys).sum()

print("Duplicate baseline keys:", duplicates)

assert duplicates == 0

# 3. Original columns unchanged
print("\n3. ORIGINAL FEATURE PRESERVATION")

original_columns = list(V1.columns)

for col in original_columns:
    if col == "PATNO":
        a = V1[col].astype(str)
        b = V2[col].astype(str)
    else:
        a = V1[col]
        b = V2[col]

    if pd.api.types.is_numeric_dtype(a):
        same = np.allclose(
            pd.to_numeric(a, errors="coerce"),
            pd.to_numeric(b, errors="coerce"),
            equal_nan=True
        )
    else:
        same = a.fillna("<NA>").astype(str).equals(
            b.fillna("<NA>").astype(str)
        )

    print(f"{col}: {'PASS' if same else 'FAIL'}")

    assert same, f"Original column changed: {col}"

# 4. New feature missingness
print("\n4. NEW FEATURE MISSINGNESS")

new_features = [
    "NP1RTOT",
    "NP1PTOT",
    "NP2PTOT",
    "NP4TOT",
    "ESS_TOTAL"
]

for col in new_features:
    missing = V2[col].isna().sum()

    print(
        f"{col}: missing={missing}, "
        f"coverage={(1 - missing / len(V2)) * 100:.2f}%"
    )

# 5. Score ranges
print("\n5. CLINICAL SCORE RANGES")

ranges = {
    "NP1RTOT": (0, 28),
    "NP1PTOT": (0, 28),
    "NP2PTOT": (0, 52),
    "NP4TOT": (0, 24),
    "ESS_TOTAL": (0, 24)
}

for col, (minimum, maximum) in ranges.items():

    values = pd.to_numeric(
        V2[col],
        errors="coerce"
    ).dropna()

    invalid = (
        (values < minimum) |
        (values > maximum) |
        (values % 1 != 0)
    ).sum()

    print(
        f"{col}: min={values.min()}, "
        f"max={values.max()}, "
        f"invalid={invalid}"
    )

# 6. Epworth total verification
print("\n6. EPWORTH TOTAL VALIDATION")

from project_config import get_raw_data_file

epworth = pd.read_csv(
    get_raw_data_file("Epworth_Sleepiness_Scale_24Nov2026.csv")
)

ess_columns = [f"ESS{i}" for i in range(1, 9)]

for col in ess_columns:
    epworth[col] = pd.to_numeric(
        epworth[col],
        errors="coerce"
    )

epworth["EXPECTED_ESS"] = epworth[ess_columns].sum(
    axis=1,
    min_count=8
)
V2["PATNO"] = (
    pd.to_numeric(V2["PATNO"], errors="coerce")
    .astype("Int64")
    .astype(str)
)

epworth["PATNO"] = (
    pd.to_numeric(epworth["PATNO"], errors="coerce")
    .astype("Int64")
    .astype(str)
)

epworth["EVENT_ID"] = epworth["EVENT_ID"].astype(str).str.strip()

epworth["BASELINE_MONTH"] = pd.to_datetime(
    epworth["INFODT"],
    format="%m/%Y",
    errors="coerce"
).dt.to_period("M").astype(str)

# Remove exact duplicate participant-visit questionnaire records
epworth = epworth.drop_duplicates(
    subset=[
        "PATNO",
        "BASELINE_MONTH",
        "EVENT_ID",
        *ess_columns
    ]
).copy()

check = V2[
    ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID", "ESS_TOTAL"]
].merge(
    epworth[
        [
            "PATNO",
            "BASELINE_MONTH",
            "EVENT_ID",
            "EXPECTED_ESS"
        ]
    ],
    left_on=[
        "PATNO",
        "BASELINE_MONTH",
        "BASELINE_EVENT_ID"
    ],
    right_on=[
        "PATNO",
        "BASELINE_MONTH",
        "EVENT_ID"
    ],
    how="left",
    validate="one_to_one"
)

valid = check.dropna(
    subset=["ESS_TOTAL", "EXPECTED_ESS"]
)

differences = (
    valid["ESS_TOTAL"] - valid["EXPECTED_ESS"]
).abs()

print("Verified Epworth totals:", len(valid))
print("Incorrect totals:", int((differences > 0).sum()))

assert (differences == 0).all()

# 7. Final result
print("\n" + "=" * 70)
print("V2 INTEGRITY AUDIT COMPLETE")
print("Rows:", len(V2))
print("Participants:", V2["PATNO"].nunique())
print("Columns:", len(V2.columns))
print("=" * 70)
