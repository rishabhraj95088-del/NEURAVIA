from __future__ import annotations

import argparse
import json
import os
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

COHORTS = {
    "neurocon": ROOT / "dataset/raw/imaging/mri/neurocon/neurocon",
    "taowu": ROOT / "dataset/raw/imaging/mri/taowu/Taowu_version-1.0/taowu",
}

OUTPUT_ROOT = ROOT / "dataset/processed/imaging/mri/cohort_batch"
CONTAINER = ROOT / "tools/freesurfer/freesurfer_7.3.2_sandbox"
N4 = Path("/usr/lib/ants/N4BiasFieldCorrection")

QC_COLUMNS = [
    "general white matter",
    "general grey matter",
    "general csf",
    "cerebellum",
    "brainstem",
    "thalamus",
    "putamen+pallidum",
    "hippocampus+amygdala",
]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run_command(command, timeout=3600):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}):\n"
            f"{result.stderr[-4000:]}"
        )


def validate_image(path: Path, reference: Path | None = None):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty image: {path}")

    image = nib.load(str(path))

    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D MRI, received {image.shape}")

    data = image.get_fdata(dtype=np.float32)

    if not np.isfinite(data).all() or not np.any(data != 0):
        raise ValueError("Image contains invalid or empty voxel data")

    if reference:
        original = nib.load(str(reference))

        if image.shape != original.shape:
            raise ValueError("Image dimensions changed")

        if not np.allclose(
            image.header.get_zooms()[:3],
            original.header.get_zooms()[:3],
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Voxel spacing changed")

    return image


def process_scan(cohort: str, source: Path):
    participant_id = source.parent.parent.name
    output = OUTPUT_ROOT / cohort / participant_id
    output.mkdir(parents=True, exist_ok=True)

    report_file = output / "processing_report.json"

    if report_file.exists():
        try:
            previous = json.loads(report_file.read_text())
            if previous.get("status") == "success":
                return {
                    "cohort": cohort,
                    "participant_id": participant_id,
                    "status": "skipped",
                    "reason": "Already successfully processed",
                }
        except (ValueError, OSError):
            pass

    corrected = output / "t1w_n4.nii.gz"
    biasfield = output / "n4_biasfield.nii.gz"
    segmentation = output / "synthseg.nii.gz"
    volumes_file = output / "volumes.csv"
    qc_file = output / "qc.csv"

    temp_corrected = output / "t1w_n4.tmp.nii.gz"
    temp_biasfield = output / "n4_biasfield.tmp.nii.gz"
    temp_segmentation = output / "synthseg.tmp.nii.gz"
    temp_volumes = output / "volumes.tmp.csv"
    temp_qc = output / "qc.tmp.csv"

    report = {
        "cohort": cohort,
        "participant_id": participant_id,
        "source": str(source.relative_to(ROOT)),
        "status": "processing",
        "started_at": timestamp(),
        "pipeline": "N4 + FreeSurfer SynthSeg",
    }

    try:
        print(f"\n[{cohort}] {participant_id}: validating T1", flush=True)
        validate_image(source)

        print(f"[{cohort}] {participant_id}: N4 correction", flush=True)

        run_command([
            str(N4),
            "-d", "3",
            "-i", str(source),
            "-o", f"[{temp_corrected},{temp_biasfield}]",
            "-s", "4",
            "-b", "[180]",
            "-c", "[50x50x30x20,0.0000001]",
        ])

        validate_image(temp_corrected, source)
        validate_image(temp_biasfield, source)

        temp_corrected.replace(corrected)
        temp_biasfield.replace(biasfield)

        print(f"[{cohort}] {participant_id}: SynthSeg", flush=True)

        run_command([
            "apptainer", "exec",
            "--bind", f"{ROOT}:{ROOT}",
            "--pwd", str(ROOT),
            str(CONTAINER),
            "mri_synthseg",
            "--i", str(corrected),
            "--o", str(temp_segmentation),
            "--vol", str(temp_volumes),
            "--qc", str(temp_qc),
            "--threads", "1",
            "--cpu",
            "--fast",
        ])

        validate_image(temp_segmentation, corrected)

        if not temp_volumes.is_file() or not temp_qc.is_file():
            raise RuntimeError("SynthSeg outputs are incomplete")

        volumes = pd.read_csv(temp_volumes)
        qc = pd.read_csv(temp_qc)

        if len(volumes) != 1 or len(qc) != 1:
            raise RuntimeError("Unexpected SynthSeg output format")

        missing = [column for column in QC_COLUMNS if column not in qc.columns]
        if missing:
            raise RuntimeError(f"Missing QC columns: {missing}")

        qc_values = pd.to_numeric(qc.iloc[0][QC_COLUMNS], errors="coerce")
        volume_values = pd.to_numeric(
            volumes.iloc[0, 1:], errors="coerce"
        ).to_numpy(dtype=float)

        if not np.isfinite(qc_values.to_numpy(dtype=float)).all():
            raise RuntimeError("Invalid QC measurements")

        if not np.isfinite(volume_values).all() or np.any(volume_values < 0):
            raise RuntimeError("Invalid regional volume measurements")

        temp_segmentation.replace(segmentation)
        temp_volumes.replace(volumes_file)
        temp_qc.replace(qc_file)

        image = nib.load(str(corrected))

        report.update({
            "status": "success",
            "analysis_status": "segmentation_completed_not_clinically_interpreted",
            "finished_at": timestamp(),
            "image_shape": list(image.shape),
            "voxel_spacing_mm": [
                float(x) for x in image.header.get_zooms()[:3]
            ],
            "qc": {
                str(key): float(value)
                for key, value in qc.iloc[0][QC_COLUMNS].items()
            },
            "outputs": [
                corrected.name,
                biasfield.name,
                segmentation.name,
                volumes_file.name,
                qc_file.name,
            ],
        })

        print(f"[{cohort}] {participant_id}: SUCCESS", flush=True)

        return {
            "cohort": cohort,
            "participant_id": participant_id,
            "status": "success",
            "reason": "",
        }

    except Exception as exc:
        report.update({
            "status": "failed",
            "finished_at": timestamp(),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })

        print(f"[{cohort}] {participant_id}: FAILED: {exc}", flush=True)

        return {
            "cohort": cohort,
            "participant_id": participant_id,
            "status": "failed",
            "reason": str(exc),
        }

    finally:
        for path in (
            temp_corrected,
            temp_biasfield,
            temp_segmentation,
            temp_volumes,
            temp_qc,
        ):
            path.unlink(missing_ok=True)

        report_file.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohort",
        choices=["neurocon", "taowu", "all"],
        default="all",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not N4.is_file():
        raise FileNotFoundError(f"ANTs N4 not found: {N4}")

    if not CONTAINER.exists():
        raise FileNotFoundError(f"SynthSeg container not found: {CONTAINER}")

    env = os.environ.copy()
    env["APPTAINER_TMPDIR"] = str(Path.home() / "apptainer_tmp")
    env["APPTAINER_CACHEDIR"] = str(Path.home() / "apptainer_cache")

    (Path.home() / "apptainer_tmp").mkdir(exist_ok=True)
    (Path.home() / "apptainer_cache").mkdir(exist_ok=True)

    selected = (
        list(COHORTS)
        if args.cohort == "all"
        else [args.cohort]
    )

    results = []

    for cohort in selected:
        sources = sorted(COHORTS[cohort].glob("sub-*/anat/*_T1w.nii.gz"))

        if not sources:
            raise FileNotFoundError(f"No T1 scans found for {cohort}")

        if args.limit > 0:
            sources = sources[:args.limit]

        print(f"\n{cohort}: discovered {len(sources)} T1 scans")

        for source in sources:
            result = process_scan(cohort, source)
            results.append(result)

            manifest = pd.DataFrame(results)
            manifest.to_csv(
                OUTPUT_ROOT / "processing_manifest.csv",
                index=False,
            )

    manifest = pd.DataFrame(results)
    manifest.to_csv(
        OUTPUT_ROOT / "processing_manifest.csv",
        index=False,
    )

    print("\nPROCESSING SUMMARY")
    print(manifest.groupby(["cohort", "status"]).size().to_string())
    print(f"\nManifest: {OUTPUT_ROOT / 'processing_manifest.csv'}")


if __name__ == "__main__":
    main()
