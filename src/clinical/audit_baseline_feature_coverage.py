from pathlib import Path
import pandas as pd
import os

DATA_DIR = Path(os.environ["NEURAVIA_DATA_DIR"])
PROCESSED = Path("dataset/processed")

FILES = {
    "Age": "Age_at_visit_*.csv",
    "PD history": "PD_Diagnosis_History_*.csv",
    "MDS-UPDRS I": "MDS-UPDRS_Part_I_*.csv",
    "MDS-UPDRS II": "MDS_UPDRS_Part_II__Patient_Questionnaire_*.csv",
    "MDS-UPDRS IV": "MDS-UPDRS_Part_IV__Motor_Complications_*.csv",
    "LEDD": "LEDD_Concomitant_Medication_Log_*.csv",
    "Schwab England": "Modified_Schwab___England_*.csv",
    "SCOPA-AUT": "SCOPA-AUT_*.csv",
}

def normalize(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.upper()
    )

for horizon in [24, 36]:
    path = PROCESSED / f"neuravia_longitudinal_dataset_{horizon}m_v1.csv"
    baseline = pd.read_csv(path, dtype={"PATNO": "string",
                                        "BASELINE_EVENT_ID": "string"})

    baseline["PATNO_KEY"] = normalize(baseline["PATNO"])
    baseline["EVENT_KEY"] = normalize(baseline["BASELINE_EVENT_ID"])

    print("\n" + "=" * 65)
    print(f"{horizon}-MONTH BASELINE FEATURE COVERAGE")
    print("=" * 65)
    print("Baseline participants:", baseline["PATNO_KEY"].nunique())

    for label, pattern in FILES.items():
        matches = list(DATA_DIR.glob(pattern))

        if not matches:
            print(f"\n{label}: FILE NOT FOUND")
            continue

        file_path = matches[0]
        clinical = pd.read_csv(file_path, low_memory=False,
                               dtype={"PATNO": "string",
                                      "EVENT_ID": "string"})

        required = {"PATNO", "EVENT_ID"}
        if not required.issubset(clinical.columns):
            print(f"\n{label}: Missing PATNO/EVENT_ID columns")
            continue

        clinical["PATNO_KEY"] = normalize(clinical["PATNO"])
        clinical["EVENT_KEY"] = normalize(clinical["EVENT_ID"])

        valid = clinical.dropna(subset=["PATNO_KEY", "EVENT_KEY"])
        source_keys = set(zip(valid["PATNO_KEY"], valid["EVENT_KEY"]))
        baseline_keys = set(zip(
            baseline["PATNO_KEY"], baseline["EVENT_KEY"]
        ))

        matched = baseline_keys & source_keys
        matched_patnos = {patno for patno, event in matched}

        print(f"\n{label}")
        print("  File:", file_path.name)
        print("  Source rows:", len(clinical))
        print("  Matching baseline participants:", len(matched_patnos))
        print("  Coverage: {:.1f}%".format(
            100 * len(matched_patnos) / baseline["PATNO_KEY"].nunique()
        ))
        print("  Matching participant/event pairs:", len(matched))

print("\nBASELINE COVERAGE AUDIT COMPLETE")
