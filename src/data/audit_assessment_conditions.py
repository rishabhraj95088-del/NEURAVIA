
from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

OUTPUT = Path(
    "evaluation/assessment_conditions_audit.csv"
)

print("=" * 70)
print("NEURAVIA - ASSESSMENT CONDITIONS AUDIT")
print("=" * 70)

# Load original PPMI data
df = pd.read_csv(SOURCE, low_memory=False)

# Parse month/year assessment dates
df["ASSESSMENT_DATE"] = pd.to_datetime(
    df["INFODT"],
    format="%m/%Y",
    errors="coerce"
)

# Keep explicitly OFF-state assessments with valid scores
off = df[
    (df["PDSTATE"] == "OFF")
    & df["NP3TOT"].notna()
    & df["ASSESSMENT_DATE"].notna()
].copy()

# Select baseline OFF assessment
baseline = off[
    off["EVENT_ID"] == "BL"
].copy()

baseline = baseline.sort_values("ASSESSMENT_DATE")

baseline = baseline.drop_duplicates(
    subset="PATNO",
    keep="last"
)

baseline = baseline[
    [
        "PATNO",
        "ASSESSMENT_DATE",
        "NP3TOT",
        "PAG_NAME",
        "HRPOSTMED"
    ]
].rename(columns={
    "ASSESSMENT_DATE": "BASELINE_DATE",
    "NP3TOT": "BASELINE_NP3TOT",
    "PAG_NAME": "BASELINE_PAGE",
    "HRPOSTMED": "BASELINE_HRPOSTMED"
})

# Find future assessments 10-14 months after baseline
future = off.merge(
    baseline[["PATNO", "BASELINE_DATE"]],
    on="PATNO",
    how="inner"
)

future["FOLLOWUP_MONTH"] = (
    (future["ASSESSMENT_DATE"].dt.year
     - future["BASELINE_DATE"].dt.year) * 12
    + future["ASSESSMENT_DATE"].dt.month
    - future["BASELINE_DATE"].dt.month
)

future = future[
    future["FOLLOWUP_MONTH"].between(10, 14)
].copy()

# Closest to month 12; earlier date wins ties
future["DISTANCE_FROM_12"] = (
    future["FOLLOWUP_MONTH"] - 12
).abs()

future = future.sort_values(
    ["PATNO", "DISTANCE_FROM_12", "ASSESSMENT_DATE"]
)

future = future.drop_duplicates(
    subset="PATNO",
    keep="first"
)

future = future[
    [
        "PATNO",
        "ASSESSMENT_DATE",
        "NP3TOT",
        "PAG_NAME",
        "HRPOSTMED",
        "FOLLOWUP_MONTH"
    ]
].rename(columns={
    "ASSESSMENT_DATE": "FOLLOWUP_DATE",
    "NP3TOT": "TARGET_NP3TOT",
    "PAG_NAME": "FOLLOWUP_PAGE",
    "HRPOSTMED": "FOLLOWUP_HRPOSTMED"
})

# Match selected participants with processed dataset
processed = pd.read_csv(
    "dataset/processed/neuravia_clinical_dataset.csv"
)

audit = processed[
    ["PATNO", "BASELINE_DATE", "FOLLOWUP_DATE"]
].copy()

audit["BASELINE_DATE"] = pd.to_datetime(
    audit["BASELINE_DATE"]
)

audit["FOLLOWUP_DATE"] = pd.to_datetime(
    audit["FOLLOWUP_DATE"]
)

audit = audit.merge(
    baseline,
    on="PATNO",
    how="left",
    validate="one_to_one"
)

audit = audit.merge(
    future,
    on="PATNO",
    how="left",
    validate="one_to_one"
)

# Validate that reconstructed dates match processed dates
print("\n1. DATASET RECONSTRUCTION")
print("Processed participants:", len(processed))
print("Audited participants:", len(audit))

print(
    "Baseline date mismatches:",
    (audit["BASELINE_DATE_x"] != audit["BASELINE_DATE_y"]).sum()
)

print(
    "Follow-up date mismatches:",
    (audit["FOLLOWUP_DATE_x"] != audit["FOLLOWUP_DATE_y"]).sum()
)

# Availability
print("\n2. MEDICATION TIMING AVAILABILITY")

for col in ["BASELINE_HRPOSTMED", "FOLLOWUP_HRPOSTMED"]:
    print(
        col,
        "| Available:", audit[col].notna().sum(),
        "| Missing:", audit[col].isna().sum()
    )

# Descriptive statistics
print("\n3. BASELINE MEDICATION TIMING")
print(
    audit["BASELINE_HRPOSTMED"]
    .describe()
    .round(2)
    .to_string()
)

print("\n4. FOLLOW-UP MEDICATION TIMING")
print(
    audit["FOLLOWUP_HRPOSTMED"]
    .describe()
    .round(2)
    .to_string()
)

# Assessment page distributions
print("\n5. BASELINE ASSESSMENT PAGES")
print(
    audit["BASELINE_PAGE"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n6. FOLLOW-UP ASSESSMENT PAGES")
print(
    audit["FOLLOWUP_PAGE"]
    .value_counts(dropna=False)
    .to_string()
)

# Paired timing differences
audit["HRPOSTMED_DIFFERENCE"] = (
    audit["FOLLOWUP_HRPOSTMED"]
    - audit["BASELINE_HRPOSTMED"]
)

paired = audit.dropna(
    subset=[
        "BASELINE_HRPOSTMED",
        "FOLLOWUP_HRPOSTMED"
    ]
)

print("\n7. PAIRED MEDICATION TIMING")
print("Participants with both values:", len(paired))

if len(paired):
    print(
        paired["HRPOSTMED_DIFFERENCE"]
        .describe()
        .round(2)
        .to_string()
    )

# Save complete audit
Path("evaluation").mkdir(exist_ok=True)

audit.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)
print("\nAUDIT COMPLETE")
