
from __future__ import annotations

import argparse
import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

UPLOAD_DIR = ROOT / "dataset/uploads/mri"
OUTPUT_ROOT = (
    ROOT / "dataset/processed/imaging/mri/patient_uploads"
)

CONTAINER = ROOT / "tools/freesurfer/freesurfer_7.3.2_sandbox"
N4 = Path("/usr/lib/ants/N4BiasFieldCorrection")

N4_PARAMETERS = {
    "dimension": "3",
    "shrink_factor": "4",
    "bspline": "[180]",
    "convergence": "[50x50x30x20,0.0000001]",
}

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


def validate_image(path: Path, reference: Path | None = None):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty image: {path}")

    image = nib.load(str(path))

    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D MRI, got {image.shape}")

    data = image.get_fdata(dtype=np.float32)

    if not np.isfinite(data).all() or not np.any(data != 0):
        raise ValueError("MRI contains invalid or empty voxel data")

    if reference:
        original = nib.load(str(reference))

        if image.shape != original.shape:
            raise ValueError("MRI dimensions changed during processing")

        if not np.allclose(
            image.header.get_zooms()[:3],
            original.header.get_zooms()[:3],
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("MRI voxel spacing changed")

    return image


def run_command(command, timeout=1800, env=None):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}):\n"
            f"{result.stderr[-4000:]}"
        )


def process(scan_id: str, input_path=None, output_dir=None):
    if not scan_id or Path(scan_id).name != scan_id:
        raise ValueError("Invalid scan ID")

    if not all(c.isalnum() or c == "-" for c in scan_id):
        raise ValueError("Invalid scan ID characters")

    if input_path is not None:
        source = Path(input_path).resolve()

        if not source.is_file():
            raise FileNotFoundError(f"MRI input not found: {source}")
    else:
        candidates = [
            UPLOAD_DIR / f"{scan_id}.nii.gz",
            UPLOAD_DIR / f"{scan_id}.nii",
        ]

        existing = [p for p in candidates if p.is_file()]

        if len(existing) != 1:
            raise FileNotFoundError("Expected exactly one uploaded MRI")

        source = existing[0]

    validate_image(source)

    output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else OUTPUT_ROOT / scan_id
    )
    output.mkdir(parents=True, exist_ok=True)

    corrected = output / "t1w_n4.nii.gz"
    biasfield = output / "n4_biasfield.nii.gz"
    segmentation = output / "synthseg.nii.gz"
    volumes_file = output / "volumes.csv"
    qc_file = output / "qc.csv"
    report_file = output / "processing_report.json"

    temp_corrected = output / "t1w_n4.tmp.nii.gz"
    temp_biasfield = output / "n4_biasfield.tmp.nii.gz"
    temp_segmentation = output / "synthseg.tmp.nii.gz"
    temp_volumes = output / "volumes.tmp.csv"
    temp_qc = output / "qc.tmp.csv"

    if not N4.is_file():
        raise FileNotFoundError(f"ANTs N4 not found: {N4}")

    if not CONTAINER.exists():
        raise FileNotFoundError(f"SynthSeg container missing: {CONTAINER}")

    env = os.environ.copy()
    env["APPTAINER_TMPDIR"] = str(Path.home() / "apptainer_tmp")
    env["APPTAINER_CACHEDIR"] = str(Path.home() / "apptainer_cache")

    (Path.home() / "apptainer_tmp").mkdir(exist_ok=True)
    (Path.home() / "apptainer_cache").mkdir(exist_ok=True)

    report = {
        "scan_id": scan_id,
        "status": "processing",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": source.name,
        "pipeline": "N4 + FreeSurfer SynthSeg",
        "n4_parameters": N4_PARAMETERS,
    }

    try:
        print("STEP 1/3: N4 bias correction", flush=True)

        run_command([
            str(N4),
            "-d", "3",
            "-i", str(source),
            "-o", f"[{temp_corrected},{temp_biasfield}]",
            "-s", "4",
            "-b", "[180]",
            "-c", "[50x50x30x20,0.0000001]",
        ], env=env)

        validate_image(temp_corrected, source)
        validate_image(temp_biasfield, source)

        temp_corrected.replace(corrected)
        temp_biasfield.replace(biasfield)

        print("STEP 2/3: SynthSeg segmentation", flush=True)

        run_command([
            "apptainer", "exec",
            "--bind", f"{ROOT}:{ROOT}",
            "--bind", f"{output}:{output}",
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
        ], timeout=3600, env=env)

        validate_image(temp_segmentation, corrected)

        if not temp_volumes.is_file() or not temp_qc.is_file():
            raise RuntimeError("SynthSeg did not produce all expected outputs")

        volumes = pd.read_csv(temp_volumes)
        qc = pd.read_csv(temp_qc)

        if len(volumes) != 1 or len(qc) != 1:
            raise RuntimeError("Unexpected SynthSeg output row count")

        missing_qc = [c for c in QC_COLUMNS if c not in qc.columns]

        if missing_qc:
            raise RuntimeError(f"Missing QC columns: {missing_qc}")

        qc_values = pd.to_numeric(
            qc.iloc[0][QC_COLUMNS], errors="coerce"
        )

        if not np.isfinite(qc_values.to_numpy(dtype=float)).all():
            raise RuntimeError("Invalid SynthSeg QC measurements")

        volume_values = volumes.iloc[0, 1:].to_numpy(dtype=float)

        if not np.isfinite(volume_values).all() or np.any(volume_values < 0):
            raise RuntimeError("Invalid anatomical volume measurements")

        temp_segmentation.replace(segmentation)
        temp_volumes.replace(volumes_file)
        temp_qc.replace(qc_file)

        print("STEP 3/3: Final validation", flush=True)

        report.update({
            "status": "success",
            "analysis_status": "segmentation_completed_not_clinically_interpreted",
            "image_shape": list(nib.load(str(corrected)).shape),
            "voxel_spacing_mm": [
               float(x)
               for x in nib.load(str(corrected)).header.get_zooms()[:3]
            ],
            "qc": {
                str(k): float(v)
                for k, v in qc.iloc[0][QC_COLUMNS].items()
            },
            "outputs": {
                "corrected_mri": corrected.name,
                "bias_field": biasfield.name,
                "segmentation": segmentation.name,
                "volumes": volumes_file.name,
                "quality_control": qc_file.name,
            },
            "limitations": [
                "Segmentation is not a Parkinson's diagnosis.",
                "Regional volumes are not validated progression predictions.",
                "Research cohort QC thresholds are not individual diagnostic thresholds.",
                "No clinical interpretation or treatment recommendation is generated.",
            ],
        })

    except Exception as exc:
        report.update({
            "status": "failed",
            "error": str(exc),
        })
        raise

    finally:
        for path in (
            temp_corrected,
            temp_biasfield,
            temp_segmentation,
            temp_volumes,
            temp_qc,
        ):
            path.unlink(missing_ok=True)

        report["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        report_file.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    print("\nMRI PROCESSING COMPLETED")
    print(f"Results: {output}")
    print(f"Report: {report_file}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-id", required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    process(
        args.scan_id,
        input_path=args.input,
        output_dir=args.output_dir,
    )
