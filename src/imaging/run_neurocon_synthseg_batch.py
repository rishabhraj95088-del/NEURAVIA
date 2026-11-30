from pathlib import Path
import subprocess
import pandas as pd
import os

ROOT = Path.cwd()

MAPPING = ROOT / "reports/neurocon_subject_mri_mapping.csv"

OUTPUT = (
    ROOT / "dataset/processed/imaging/mri/"
    "neurocon_synthseg_cohort"
)

INPUT = (
    ROOT / "dataset/processed/imaging/mri/"
    "neurocon_n4/corrected"
)

CONTAINER = ROOT / "tools/freesurfer/freesurfer_7.3.2_sandbox"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MAPPING)

df = df[df["status"].isin(["PD", "NORMAL"])].copy()

print("Participants to process:", len(df))
print(df["status"].value_counts().to_string())

env = os.environ.copy()
env["APPTAINER_TMPDIR"] = str(Path.home() / "apptainer_tmp")
env["APPTAINER_CACHEDIR"] = str(Path.home() / "apptainer_cache")

results = []

for _, row in df.iterrows():

    subject = str(row["subject_id"])
    source = INPUT / f"sub-{subject}_T1w_n4.nii.gz"

    segmentation = OUTPUT / f"sub-{subject}_T1w_n4_synthseg.nii.gz"
    volumes = OUTPUT / f"sub-{subject}_volumes.csv"
    qc = OUTPUT / f"sub-{subject}_qc.csv"

    if all(p.exists() and p.stat().st_size > 0
           for p in [segmentation, volumes, qc]):
        print(f"SKIP {subject}: already complete", flush=True)
        results.append([subject, "SKIPPED"])
        continue

    if not source.exists():
        print(f"FAIL {subject}: input MRI missing", flush=True)
        results.append([subject, "MISSING_INPUT"])
        continue

    print(f"\nPROCESSING {subject}", flush=True)

    command = [
        "apptainer", "exec",
        "--bind", f"{ROOT}:{ROOT}",
        "--pwd", str(ROOT),
        str(CONTAINER),
        "mri_synthseg",
        "--i", str(source),
        "--o", str(segmentation),
        "--vol", str(volumes),
        "--qc", str(qc),
        "--threads", "1",
        "--cpu",
        "--fast"
    ]

    try:
        result = subprocess.run(
            command,
            env=env,
            check=False
        )

        valid = (
            result.returncode == 0
            and all(
                p.exists() and p.stat().st_size > 0
                for p in [segmentation, volumes, qc]
            )
        )

        status = "SUCCESS" if valid else "FAILED"

    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        status = "FAILED"

    print(f"{subject}: {status}", flush=True)
    results.append([subject, status])

    pd.DataFrame(
        results,
        columns=["subject_id", "status"]
    ).to_csv(
        ROOT / "reports/neurocon_synthseg_batch_progress.csv",
        index=False
    )

print("\n===== BATCH SUMMARY =====")

summary = pd.DataFrame(
    results,
    columns=["subject_id", "status"]
)

print(summary["status"].value_counts())
