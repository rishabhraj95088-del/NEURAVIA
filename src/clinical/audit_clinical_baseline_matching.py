from pathlib import Path
import pandas as pd
import os

DATA = Path(os.environ["NEURAVIA_DATA_DIR"])
OUT = Path("dataset/processed")

FILES = {
    "UPDRS_I": ("MDS-UPDRS_Part_I_*.csv", ["NP1RTOT"]),
    "UPDRS_II": ("MDS_UPDRS_Part_II__Patient_Questionnaire_*.csv", ["NP2PTOT"]),
    "UPDRS_IV": ("MDS-UPDRS_Part_IV__Motor_Complications_*.csv", ["NP4TOT"]),
    "SCHWAB_ENGLAND": (
        "Modified_Schwab___England_Activities_of_Daily_Living_*.csv",
        ["MSEADLG"]
    ),
    "SCOPA_AUT": ("SCOPA-AUT_*.csv", ["SCAU1", "SCAU2", "SCAU3"]),
}

def normalize_month(series):
    return pd.to_datetime(
        series.astype("string").str.strip(),
        errors="coerce",
        format="mixed"
    ).dt.to_period("M").astype("string")

for horizon in [24, 36]:
    baseline = pd.read_csv(
        OUT / f"neuravia_longitudinal_dataset_{horizon}m_v1.csv",
        dtype={"PATNO": "string"}
    )

    baseline["PATNO"] = baseline["PATNO"].str.strip()
    baseline["BASELINE_EVENT_ID"] = (
        baseline["BASELINE_EVENT_ID"].astype("string").str.strip()
    )
    baseline["BASE_MONTH"] = normalize_month(baseline["BASELINE_MONTH"])

    print("\n" + "=" * 65)
    print(f"{horizon}-MONTH BASELINE MATCHING")
    print("=" * 65)

    for name, (pattern, score_cols) in FILES.items():
        path = next(DATA.glob(pattern))
        df = pd.read_csv(path, low_memory=False, dtype={"PATNO": "string"})

        df["PATNO"] = df["PATNO"].str.strip()
        df["EVENT_ID"] = df["EVENT_ID"].astype("string").str.strip()
        df["INF_MONTH"] = normalize_month(df["INFODT"])

        merged = baseline[
            ["PATNO", "BASELINE_EVENT_ID", "BASE_MONTH"]
        ].merge(df, on="PATNO", how="left")

        exact = merged[
            (merged["EVENT_ID"] == merged["BASELINE_EVENT_ID"])
            & (merged["INF_MONTH"] == merged["BASE_MONTH"])
        ].copy()

        print(f"\n{name}")
        print("  Exact event + month participants:",
              exact["PATNO"].nunique())
        print("  Duplicate matching rows:",
              exact["PATNO"].duplicated().sum())

        available = [c for c in score_cols if c in exact.columns]
        print("  Non-missing score values:",
              exact[available].notna().sum().to_dict())

        print("  Examples:")
        print(exact[[
            "PATNO", "EVENT_ID", "INFODT", *available
        ]].head(3).to_string(index=False))

print("\nCORRECTED AUDIT COMPLETE — NO FILES MODIFIED")
