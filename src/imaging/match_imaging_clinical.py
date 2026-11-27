
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CLINICAL_FILE = (
    ROOT / "dataset/processed/imaging/clinical_visit_registry.csv"
)

INVENTORY_FILE = ROOT / "reports/imaging_inventory.csv"

OUTPUT_DIR = ROOT / "dataset/processed/imaging"
OUTPUT_FILE = OUTPUT_DIR / "imaging_clinical_registry.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CLINICAL_FILE.exists():
        raise FileNotFoundError(CLINICAL_FILE)

    clinical = pd.read_csv(
        CLINICAL_FILE,
        dtype={"PATNO": "string"}
    )

    required = [
        "PATNO",
        "BASELINE_EVENT_ID",
        "BASELINE_MONTH",
        "FOLLOWUP_EVENT_ID",
        "FOLLOWUP_MONTH",
        "BASELINE_NP3TOT",
        "TARGET_NP3TOT",
    ]

    missing = [col for col in required if col not in clinical.columns]

    if missing:
        raise ValueError(f"Missing clinical columns: {missing}")

    # Preserve every clinical visit.
    registry = clinical[required].copy()

    registry["MRI_MATCHED"] = False
    registry["DATSCAN_MATCHED"] = False
    registry["AV133_MATCHED"] = False
    registry["FBB_MATCHED"] = False

    # Inventory is only a file inventory at this stage.
    # Do not infer participant or visit matches from filenames.
    if INVENTORY_FILE.exists():
        inventory = pd.read_csv(INVENTORY_FILE)
        inventory_count = len(inventory)
    else:
        inventory_count = 0

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    registry.to_csv(OUTPUT_FILE, index=False)

    print("\n========== IMAGING-CLINICAL REGISTRY ==========")
    print("Clinical visits:", len(registry))
    print("Unique participants:", registry["PATNO"].nunique())
    print("Inventory records:", inventory_count)
    print("MRI matches:", int(registry["MRI_MATCHED"].sum()))
    print("DaTscan matches:", int(registry["DATSCAN_MATCHED"].sum()))
    print("AV-133 matches:", int(registry["AV133_MATCHED"].sum()))
    print("FBB matches:", int(registry["FBB_MATCHED"].sum()))
    print("Output:", OUTPUT_FILE)
    print("===============================================\n")

    print(
        "NOTE: No scan matches are inferred. "
        "Actual matching requires PPMI scan metadata, participant IDs, "
        "acquisition dates and visit/event information."
    )


if __name__ == "__main__":
    main()
