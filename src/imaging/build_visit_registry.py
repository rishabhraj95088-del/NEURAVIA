
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "dataset/processed/neuravia_longitudinal_dataset_v2.csv"
OUTPUT_DIR = ROOT / "dataset/processed/imaging"
OUTPUT = OUTPUT_DIR / "clinical_visit_registry.csv"

KEYS = ["PATNO", "BASELINE_EVENT_ID", "BASELINE_MONTH"]

REQUIRED = [
    "PATNO",
    "BASELINE_EVENT_ID",
    "BASELINE_MONTH",
    "FOLLOWUP_EVENT_ID",
    "FOLLOWUP_MONTH",
    "INTERVAL_MONTHS",
    "BASELINE_NP3TOT",
    "TARGET_NP3TOT",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT, dtype={"PATNO": "string"})

    missing_columns = [c for c in REQUIRED if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Normalize participant IDs without converting them to floats.
    df["PATNO"] = df["PATNO"].str.strip()

    if df["PATNO"].isna().any() or df["PATNO"].eq("").any():
        raise ValueError("Missing or empty participant IDs detected.")

    # Validate month fields.
    df["BASELINE_MONTH"] = pd.to_datetime(
        df["BASELINE_MONTH"], format="%Y-%m", errors="coerce"
    )
    df["FOLLOWUP_MONTH"] = pd.to_datetime(
        df["FOLLOWUP_MONTH"], format="%Y-%m", errors="coerce"
    )

    if df[["BASELINE_MONTH", "FOLLOWUP_MONTH"]].isna().any().any():
        raise ValueError("Invalid baseline or follow-up month detected.")

    # A visit is identified by participant, event and calendar month.
    if df.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate participant/event/month baseline visits detected."
        )

    registry = df[REQUIRED].copy()

    # Use an unambiguous YYYY-MM representation.
    registry["BASELINE_MONTH"] = (
        registry["BASELINE_MONTH"].dt.strftime("%Y-%m")
    )
    registry["FOLLOWUP_MONTH"] = (
        registry["FOLLOWUP_MONTH"].dt.strftime("%Y-%m")
    )

    registry = registry.sort_values(
        ["PATNO", "BASELINE_MONTH", "BASELINE_EVENT_ID"]
    ).reset_index(drop=True)

    registry.to_csv(OUTPUT, index=False)

    print("\n========== CLINICAL VISIT REGISTRY ==========")
    print("Source records:", len(df))
    print("Registry visits:", len(registry))
    print("Unique participants:", registry["PATNO"].nunique())
    print(
        "Participants with multiple baseline visits:",
        int((registry.groupby("PATNO").size() > 1).sum())
    )
    print("Missing participant IDs:", registry["PATNO"].isna().sum())
    print("Duplicate visit keys:", registry.duplicated(KEYS).sum())
    print("Saved:", OUTPUT)
    print("=============================================\n")


if __name__ == "__main__":
    main()
