from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

MAPPING_FILE = ROOT / "reports/neurocon_subject_mri_mapping.csv"

SYNTHSEG_DIR = (
    ROOT / "dataset/processed/imaging/mri/"
    "neurocon_synthseg_cohort"
)

OUTPUT_DIR = ROOT / "dataset/processed/imaging/mri/features"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_OUTPUT = OUTPUT_DIR / "neurocon_mri_features.csv"
STATUS_OUTPUT = REPORT_DIR / "neurocon_mri_feature_extraction.csv"

# Bilateral anatomical structures to combine.
BILATERAL = {
    "cerebral_white_matter": (
        "left cerebral white matter",
        "right cerebral white matter",
    ),
    "cerebral_cortex": (
        "left cerebral cortex",
        "right cerebral cortex",
    ),
    "lateral_ventricles": (
        "left lateral ventricle",
        "right lateral ventricle",
    ),
    "inferior_lateral_ventricles": (
        "left inferior lateral ventricle",
        "right inferior lateral ventricle",
    ),
    "cerebellum_white_matter": (
        "left cerebellum white matter",
        "right cerebellum white matter",
    ),
    "cerebellum_cortex": (
        "left cerebellum cortex",
        "right cerebellum cortex",
    ),
    "thalamus": ("left thalamus", "right thalamus"),
    "caudate": ("left caudate", "right caudate"),
    "putamen": ("left putamen", "right putamen"),
    "pallidum": ("left pallidum", "right pallidum"),
    "hippocampus": ("left hippocampus", "right hippocampus"),
    "amygdala": ("left amygdala", "right amygdala"),
    "accumbens": (
        "left accumbens area",
        "right accumbens area",
    ),
    "ventral_dc": ("left ventral DC", "right ventral DC"),
}

def load_single_row(path):
    df = pd.read_csv(path)

    if len(df) != 1:
        raise ValueError(f"Expected one row in {path.name}")

    return df.iloc[0]


def main():
    mapping = pd.read_csv(MAPPING_FILE)

    results = []
    status_rows = []

    for _, participant in mapping.iterrows():
        subject = str(participant["subject_id"])

        volume_file = SYNTHSEG_DIR / f"sub-{subject}_volumes.csv"
        qc_file = SYNTHSEG_DIR / f"sub-{subject}_qc.csv"
        segmentation_file = (
            SYNTHSEG_DIR /
            f"sub-{subject}_T1w_n4_synthseg.nii.gz"
        )

        required = [volume_file, qc_file, segmentation_file]

        if not all(p.exists() and p.stat().st_size > 0 for p in required):
            status_rows.append([subject, participant["status"], "INCOMPLETE"])
            continue

        try:
            volumes = load_single_row(volume_file)
            qc = load_single_row(qc_file)

            row = {
                "subject_id": subject,
                "diagnosis": participant["status"],
                "age": participant["age"],
                "sex": participant["sex"],
                "UPDRS_motor_ON": participant["UPDRS_motor_ON"],
                "UPDRS_motor_OFF": participant["UPDRS_motor_OFF"],
                "H_Y_stage": participant["H&Y"],
                "ICV_mm3": float(volumes["total intracranial"]),
            }

            if not np.isfinite(row["ICV_mm3"]) or row["ICV_mm3"] <= 0:
                raise ValueError("Invalid intracranial volume")

            # Combine left and right structures.
            for feature, source_columns in BILATERAL.items():
                row[f"{feature}_mm3"] = sum(
                    float(volumes[column])
                    for column in source_columns
                )

            # Individual non-bilateral structures.
            for column in [
                "3rd ventricle",
                "4th ventricle",
                "brain-stem",
                "csf",
            ]:
                row[f"{column.replace(' ', '_')}_mm3"] = float(
                    volumes[column]
                )

            # ICV-normalized regional measurements.
            for key, value in list(row.items()):
                if key.endswith("_mm3") and key != "ICV_mm3":
                    normalized_name = key.replace("_mm3", "_icv_percent")
                    row[normalized_name] = (
                        value / row["ICV_mm3"]
                    ) * 100

            # Attach SynthSeg quality-control measurements.
            for column in qc.index:
                if column != "subject":
                    row[f"qc_{column.replace(' ', '_').replace('+', '_')}"] = (
                        float(qc[column])
                    )

            results.append(row)
            status_rows.append([subject, participant["status"], "SUCCESS"])

        except Exception as exc:
            print(f"ERROR {subject}: {exc}")
            status_rows.append([subject, participant["status"], "ERROR"])

    features = pd.DataFrame(results)
    status = pd.DataFrame(
        status_rows,
        columns=["subject_id", "diagnosis", "status"]
    )

    features.to_csv(FEATURE_OUTPUT, index=False)
    status.to_csv(STATUS_OUTPUT, index=False)

    print("\n===== FEATURE EXTRACTION SUMMARY =====")
    print(status["status"].value_counts().to_string())

    if not features.empty:
        print(f"\nParticipants extracted: {len(features)}")
        print("\nParticipants by diagnosis:")
        print(features["diagnosis"].value_counts().to_string())
        print(f"\nFeature count: {len(features.columns)}")

    print(f"\nFeature dataset: {FEATURE_OUTPUT}")
    print(f"Processing report: {STATUS_OUTPUT}")


if __name__ == "__main__":
    main()
