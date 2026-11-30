from pathlib import Path
import pandas as pd

from project_config import get_raw_data_file

SOURCE = get_raw_data_file("MDS-UPDRS_Part_III_24Nov2026.csv")
OUTPUT_DIR = Path("dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    24: (22, 26),
    36: (34, 38),
}

print("Loading PPMI data...")
df = pd.read_csv(SOURCE, low_memory=False)

required = ["PATNO", "EVENT_ID", "INFODT", "PDSTATE", "NP3TOT"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["INFODT"] = pd.to_datetime(
    df["INFODT"], format="%m/%Y", errors="coerce"
)
df["NP3TOT"] = pd.to_numeric(df["NP3TOT"], errors="coerce")
df["EVENT_ID"] = df["EVENT_ID"].astype(str).str.strip().str.upper()

motor_items = [
    c for c in df.columns
    if c.startswith("NP3") and c != "NP3TOT"
]

if len(motor_items) != 33:
    raise ValueError(f"Expected 33 motor items, found {len(motor_items)}")

for col in motor_items:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Filtering OFF-state assessments...")

off = df[
    (df["PDSTATE"].astype(str).str.strip().str.upper() == "OFF")
    & df["PATNO"].notna()
    & df["INFODT"].notna()
    & df["NP3TOT"].notna()
].copy()

# Check that duplicate participant/date records do not conflict.
check_cols = motor_items + ["NP3TOT"]

for (patno, date), group in off.groupby(["PATNO", "INFODT"]):
    if len(group) > 1:
        if (group[check_cols].nunique(dropna=False) > 1).any():
            raise ValueError(
                f"Conflicting duplicate records: PATNO={patno}, DATE={date}"
            )

# Collapse identical duplicate dates while preserving event IDs.
aggregations = {col: "median" for col in check_cols}
aggregations["EVENT_ID"] = lambda values: "+".join(
    sorted(set(values.dropna().astype(str)))
)

off = (
    off.groupby(["PATNO", "INFODT"], as_index=False)
       .agg(aggregations)
       .sort_values(["PATNO", "INFODT"])
       .reset_index(drop=True)
)

# Identify original BL baseline assessments.
def contains_baseline(event_string):
    return "BL" in str(event_string).split("+")

baseline_candidates = off[
    off["EVENT_ID"].apply(contains_baseline)
].copy()

if baseline_candidates.empty:
    raise ValueError("No OFF-state BL baseline assessments found.")

# Select the earliest valid BL assessment for each participant.
baseline_candidates = baseline_candidates.sort_values(
    ["PATNO", "INFODT"]
)

baseline = (
    baseline_candidates.groupby("PATNO", as_index=False)
    .first()
)

# Only use baselines with complete motor examination inputs.
baseline_features = baseline[motor_items].notna().all(axis=1)
baseline = baseline[baseline_features].copy()

print("Eligible baseline participants:", baseline["PATNO"].nunique())

# Match each baseline to the closest eligible follow-up for each horizon.
outputs = []

for horizon, (minimum, maximum) in HORIZONS.items():
    print(f"\nBuilding {horizon}-month dataset...")

    candidates = baseline[
        ["PATNO", "INFODT", "EVENT_ID", "NP3TOT"] + motor_items
    ].merge(
        off[["PATNO", "INFODT", "EVENT_ID", "NP3TOT"] + motor_items],
        on="PATNO",
        suffixes=("_BASE", "_FOLLOWUP")
    )

    candidates["INTERVAL_MONTHS"] = (
        (candidates["INFODT_FOLLOWUP"].dt.year
         - candidates["INFODT_BASE"].dt.year) * 12
        + candidates["INFODT_FOLLOWUP"].dt.month
        - candidates["INFODT_BASE"].dt.month
    )

    candidates = candidates[
        (candidates["INTERVAL_MONTHS"].between(minimum, maximum))
        & (candidates["INFODT_FOLLOWUP"] > candidates["INFODT_BASE"])
    ].copy()

    if candidates.empty:
        print(f"No eligible {horizon}-month follow-ups found.")
        continue

    candidates["DISTANCE_FROM_TARGET"] = (
        candidates["INTERVAL_MONTHS"] - horizon
    ).abs()

    # One closest follow-up per participant.
    candidates = candidates.sort_values(
        ["PATNO", "DISTANCE_FROM_TARGET", "INFODT_FOLLOWUP"]
    )

    selected = candidates.drop_duplicates(
        subset=["PATNO"], keep="first"
    ).copy()

    result = pd.DataFrame({
        "PATNO": selected["PATNO"],
        "HORIZON_MONTHS": horizon,
        "BASELINE_MONTH": selected["INFODT_BASE"].dt.strftime("%Y-%m"),
        "FOLLOWUP_MONTH": selected["INFODT_FOLLOWUP"].dt.strftime("%Y-%m"),
        "BASELINE_EVENT_ID": selected["EVENT_ID_BASE"],
        "FOLLOWUP_EVENT_ID": selected["EVENT_ID_FOLLOWUP"],
        "INTERVAL_MONTHS": selected["INTERVAL_MONTHS"].astype(int),
        "BASELINE_NP3TOT": selected["NP3TOT_BASE"],
        "TARGET_NP3TOT": selected["NP3TOT_FOLLOWUP"],
    })

    # Only baseline motor items are model inputs.
    for col in motor_items:
        result[f"BASELINE_{col}"] = selected[f"{col}_BASE"]

    result["SCORE_CHANGE"] = (
        result["TARGET_NP3TOT"] - result["BASELINE_NP3TOT"]
    )

    result["FOLLOWUP_MOTOR_ITEMS_COMPLETE"] = (
        selected[[f"{c}_FOLLOWUP" for c in motor_items]]
        .notna().all(axis=1).values
    )

    if result["PATNO"].duplicated().any():
        raise ValueError(f"Duplicate participants in {horizon}-month dataset.")

    if result["TARGET_NP3TOT"].isna().any():
        raise ValueError(f"Missing target scores in {horizon}-month dataset.")

    output = OUTPUT_DIR / f"neuravia_longitudinal_dataset_{horizon}m_v1.csv"
    result.to_csv(output, index=False)
    outputs.append(result)

    print("Saved:", output)
    print("Participants:", result["PATNO"].nunique())
    print("Interval distribution:")
    print(result["INTERVAL_MONTHS"].value_counts().sort_index().to_dict())
    print("Missing baseline motor values:",
          result[[f"BASELINE_{c}" for c in motor_items]].isna().sum().sum())
    print("Complete follow-up motor examinations:",
          int(result["FOLLOWUP_MOTOR_ITEMS_COMPLETE"].sum()))

if not outputs:
    raise ValueError("No long-term datasets were generated.")

# Save a combined audit summary.
audit = pd.DataFrame([
    {
        "HORIZON_MONTHS": int(horizon),
        "PARTICIPANTS": len(group),
        "MEAN_INTERVAL_MONTHS": round(group["INTERVAL_MONTHS"].mean(), 2),
        "MIN_INTERVAL_MONTHS": int(group["INTERVAL_MONTHS"].min()),
        "MAX_INTERVAL_MONTHS": int(group["INTERVAL_MONTHS"].max()),
        "MEAN_BASELINE_SCORE": round(group["BASELINE_NP3TOT"].mean(), 2),
        "MEAN_TARGET_SCORE": round(group["TARGET_NP3TOT"].mean(), 2),
        "MEAN_SCORE_CHANGE": round(group["SCORE_CHANGE"].mean(), 2),
    }
    for horizon, group in [
        (24, x) for x in outputs if x["HORIZON_MONTHS"].iloc[0] == 24
    ] + [
        (36, x) for x in outputs if x["HORIZON_MONTHS"].iloc[0] == 36
    ]
])

audit_path = OUTPUT_DIR / "neuravia_long_term_dataset_audit_v1.csv"
audit.to_csv(audit_path, index=False)

print("\n========== LONG-TERM DATASET BUILD COMPLETE ==========")
print(audit.to_string(index=False))
print("Audit:", audit_path)
print("Original V1/V2 datasets and models were not modified.")
