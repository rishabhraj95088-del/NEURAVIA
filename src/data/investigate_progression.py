
from pathlib import Path

import pandas as pd

PROGRESSION_PATH = Path(
    "evaluation/progression_analysis.csv"
)

CONDITIONS_PATH = Path(
    "evaluation/assessment_conditions_audit.csv"
)

OUTPUT_PATH = Path(
    "evaluation/progression_diagnostics.csv"
)

progression = pd.read_csv(PROGRESSION_PATH)

conditions = pd.read_csv(CONDITIONS_PATH)

# Select assessment condition information
condition_columns = [
    "PATNO",
    "BASELINE_PAGE",
    "BASELINE_HRPOSTMED",
    "FOLLOWUP_PAGE",
    "FOLLOWUP_HRPOSTMED"
]

conditions = conditions[condition_columns]

# Merge by participant
df = progression.merge(
    conditions,
    on="PATNO",
    how="left",
    validate="one_to_one"
)

# Absolute score change
df["ABSOLUTE_CHANGE"] = df["SCORE_CHANGE"].abs()

# Display major score changes
large_changes = df[
    df["ABSOLUTE_CHANGE"] >= 15
].copy()

large_changes = large_changes.sort_values(
    "SCORE_CHANGE",
    ascending=False
)

print("=" * 70)
print("NEURAVIA - PROGRESSION DIAGNOSTICS")
print("=" * 70)

print("\nTOTAL PARTICIPANTS:", len(df))

print(
    "\nPARTICIPANTS WITH ABSOLUTE CHANGE >= 15:",
    len(large_changes)
)

print("\nLARGE SCORE CHANGES")

print(
    large_changes[
        [
            "PATNO",
            "BASELINE_NP3TOT",
            "TARGET_NP3TOT",
            "SCORE_CHANGE",
            "FOLLOWUP_MONTH",
            "BASELINE_PAGE",
            "FOLLOWUP_PAGE",
            "BASELINE_HRPOSTMED",
            "FOLLOWUP_HRPOSTMED"
        ]
    ].to_string(index=False)
)

print("\nASSESSMENT PAGE COMPARISON")

print(
    pd.crosstab(
        df["BASELINE_PAGE"],
        df["FOLLOWUP_PAGE"]
    ).to_string()
)

print("\nCHANGE BY FOLLOW-UP ASSESSMENT PAGE")

print(
    df.groupby("FOLLOWUP_PAGE")["SCORE_CHANGE"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
    .to_string()
)

print("\nMEDICATION TIMING AVAILABILITY")

print(
    "Baseline available:",
    df["BASELINE_HRPOSTMED"].notna().sum()
)

print(
    "Follow-up available:",
    df["FOLLOWUP_HRPOSTMED"].notna().sum()
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved:", OUTPUT_PATH)

print("\nDIAGNOSTICS COMPLETE")
