from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")

OUTPUT_DIR = Path("dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "neuravia_longitudinal_dataset_v1.csv"
AUDIT = OUTPUT_DIR / "neuravia_longitudinal_transitions_v1.csv"

print("Loading source data...")
df = pd.read_csv(SOURCE, low_memory=False)

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="mixed", errors="coerce"
)
df["NP3TOT"] = pd.to_numeric(df["NP3TOT"], errors="coerce")

motor_items = [
    c for c in df.columns
    if c.startswith("NP3") and c != "NP3TOT"
]

if len(motor_items) != 33:
    raise ValueError(
        f"Expected 33 motor items, found {len(motor_items)}"
    )

for col in motor_items:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Filtering valid OFF-state assessments...")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

# Check duplicate participant-date records before collapsing them.
for (patno, date), group in off.groupby(["PATNO", "INFODT"]):
    if len(group) > 1:
        numeric_columns = motor_items + ["NP3TOT"]
        if (group[numeric_columns].nunique(dropna=False) > 1).any():
            raise ValueError(
                f"Conflicting duplicate records: PATNO={patno}, DATE={date}"
            )

# Preserve all event IDs for duplicate dates rather than choosing one.
aggregations = {
    col: "median" for col in motor_items + ["NP3TOT"]
}
aggregations["EVENT_ID"] = (
    lambda values: "+".join(
        sorted(set(values.dropna().astype(str)))
    )
)

off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(aggregations)
       .sort_values(["PATNO", "INFODT"])
       .reset_index(drop=True)
)

print("Creating consecutive OFF-assessment pairs...")

off["NEXT_DATE"] = off.groupby("PATNO")["INFODT"].shift(-1)
off["NEXT_SCORE"] = off.groupby("PATNO")["NP3TOT"].shift(-1)
off["NEXT_EVENT_ID"] = off.groupby("PATNO")["EVENT_ID"].shift(-1)

off["INTERVAL_MONTHS"] = (
    (off["NEXT_DATE"].dt.year - off["INFODT"].dt.year) * 12
    + off["NEXT_DATE"].dt.month
    - off["INFODT"].dt.month
)

cohort = off[
    off["INTERVAL_MONTHS"].between(10, 14)
    & off["NEXT_DATE"].notna()
    & off["NEXT_SCORE"].notna()
].copy()

# Construct model-ready columns.
result = pd.DataFrame({
    "PATNO": cohort["PATNO"].values,
    "BASELINE_MONTH": cohort["INFODT"].dt.strftime("%Y-%m").values,
    "FOLLOWUP_MONTH": cohort["NEXT_DATE"].dt.strftime("%Y-%m").values,
    "BASELINE_EVENT_ID": cohort["EVENT_ID"].values,
    "FOLLOWUP_EVENT_ID": cohort["NEXT_EVENT_ID"].values,
    "INTERVAL_MONTHS": cohort["INTERVAL_MONTHS"].astype(int).values,
    "BASELINE_NP3TOT": cohort["NP3TOT"].values,
    "TARGET_NP3TOT": cohort["NEXT_SCORE"].values,
})

result["EVENT_TRANSITION"] = (
    result["BASELINE_EVENT_ID"].astype(str)
    + " -> "
    + result["FOLLOWUP_EVENT_ID"].astype(str)
)

# Only baseline motor items become model input features.
for col in motor_items:
    result[f"BASELINE_{col}"] = cohort[col].values

result["SCORE_CHANGE"] = (
    result["TARGET_NP3TOT"] - result["BASELINE_NP3TOT"]
)

result = result.sort_values(
    ["PATNO", "BASELINE_MONTH"]
).reset_index(drop=True)

# Final integrity checks.
if result.duplicated(
    ["PATNO", "BASELINE_MONTH", "FOLLOWUP_MONTH"]
).any():
    raise ValueError("Duplicate participant-month pairs detected.")

if result[motor_items and [
    f"BASELINE_{c}" for c in motor_items
]].isna().any().any():
    raise ValueError("Missing baseline motor item detected.")

# Save versioned outputs.
result.to_csv(OUTPUT, index=False)

transition_audit = (
    result.groupby(
        ["BASELINE_EVENT_ID", "FOLLOWUP_EVENT_ID"],
        dropna=False
    )
    .size()
    .reset_index(name="INTERVAL_COUNT")
    .sort_values("INTERVAL_COUNT", ascending=False)
)

transition_audit.to_csv(AUDIT, index=False)

print("\n========== DATASET BUILD COMPLETE ==========")
print("Dataset:", OUTPUT)
print("Transition audit:", AUDIT)
print("Total assessment pairs:", len(result))
print("Unique participants:", result["PATNO"].nunique())
print("Number of features:", len(result.columns))
print("Baseline motor items:", len(motor_items))
print("Missing baseline motor values:",
      result[[f"BASELINE_{c}" for c in motor_items]].isna().sum().sum())
print("Missing target scores:", result["TARGET_NP3TOT"].isna().sum())

print("\nInterval distribution:")
print(result["INTERVAL_MONTHS"].value_counts().sort_index())

print("\nTop event transitions:")
print(transition_audit.head(15).to_string(index=False))

print("\nOriginal source data was not modified.")
