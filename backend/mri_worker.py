import os
import re
import time
import uuid
import socket
import logging
import tempfile
import threading
import traceback
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from backend.storage import download_file, upload_file
from src.imaging.process_uploaded_mri import process


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv("NEURAVIA_API_URL", "").rstrip("/")
WORKER_TOKEN = os.getenv("MRI_WORKER_TOKEN", "")
try:
    POLL_SECONDS = int(os.getenv("MRI_WORKER_POLL_SECONDS", "10"))
except ValueError as exc:
    raise RuntimeError(
        "MRI_WORKER_POLL_SECONDS must be a positive integer."
    ) from exc

if POLL_SECONDS < 1:
    raise RuntimeError(
        "MRI_WORKER_POLL_SECONDS must be at least 1."
    )

WORKER_ID = os.getenv(
    "MRI_WORKER_ID",
    f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
)

WORKER_ID = re.sub(r"[^A-Za-z0-9._-]", "-", WORKER_ID)[:120]

REQUIRED_ENV = [
    "B2_KEY_ID",
    "B2_APPLICATION_KEY",
    "B2_BUCKET_NAME",
    "B2_ENDPOINT_URL",
    "B2_REGION",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("neuravia-worker")

HEADERS = {
    "X-MRI-Worker-Token": WORKER_TOKEN,
}


def validate_configuration():
    missing = [
        name for name in REQUIRED_ENV
        if not os.getenv(name)
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variables: {', '.join(missing)}"
        )

    if not API_URL.startswith("https://"):
        raise RuntimeError("NEURAVIA_API_URL must use HTTPS.")

    if len(WORKER_TOKEN) < 32:
        raise RuntimeError("MRI_WORKER_TOKEN is missing or invalid.")

    if len(WORKER_ID) < 3:
        raise RuntimeError("MRI_WORKER_ID must contain at least 3 characters.")


# --------------------------------------------------
# API communication
# --------------------------------------------------

def api_post(path, payload, timeout=60):
    response = requests.post(
        f"{API_URL}{path}",
        json=payload,
        headers=HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


# --------------------------------------------------
# Job lease heartbeat
# --------------------------------------------------

class LeaseHeartbeat(threading.Thread):

    def __init__(self, job_id, lease_token):
        super().__init__(daemon=True)
        self.job_id = job_id
        self.lease_token = lease_token
        self.stop_event = threading.Event()
        self.lease_lost = threading.Event()

    def run(self):
        while not self.stop_event.wait(240):
            renewed = False

            for attempt in range(3):
                if self.stop_event.is_set():
                    return

                try:
                    api_post(
                        f"/mri/worker/jobs/{self.job_id}/heartbeat",
                        {
                            "worker_id": WORKER_ID,
                            "lease_token": self.lease_token,
                        },
                        timeout=30,
                    )

                    logger.info("Job lease renewed: %s", self.job_id)
                    renewed = True
                    break

                except requests.RequestException as exc:
                    logger.warning(
                        "Heartbeat attempt %s failed: %s",
                        attempt + 1,
                        exc,
                    )

                    if attempt < 2:
                        self.stop_event.wait(20)

            if not renewed:
                logger.error("Lost job lease: %s", self.job_id)
                self.lease_lost.set()
                return

    def stop(self):
        self.stop_event.set()


# --------------------------------------------------
# Job validation
# --------------------------------------------------

def validate_job(job):
    scan_id = job.get("scan_id")
    attempt = job.get("attempt")
    input_key = job.get("input_key")
    output_prefix = job.get("output_prefix")

    try:
        uuid.UUID(scan_id)
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid scan ID received from API.")

    if not isinstance(attempt, int) or attempt < 1:
        raise ValueError("Invalid job attempt number.")

    allowed_inputs = {
        f"mri/uploads/{scan_id}.nii",
        f"mri/uploads/{scan_id}.nii.gz",
    }

    if input_key not in allowed_inputs:
        raise ValueError("Unexpected MRI input object key.")

    expected_prefix = (
        f"mri/results/{scan_id}/attempt-{attempt}"
    )

    if output_prefix != expected_prefix:
        raise ValueError("Unexpected MRI output prefix.")

    lease_token = job.get("lease_token")

    if not isinstance(lease_token, str) or len(lease_token) < 40:
        raise ValueError("Invalid job lease token.")

    return scan_id, attempt, input_key, output_prefix, lease_token


# --------------------------------------------------
# Job failure reporting
# --------------------------------------------------

def report_failure(job_id, lease_token, error):
    try:
        api_post(
            f"/mri/worker/jobs/{job_id}/fail",
            {
                "worker_id": WORKER_ID,
                "lease_token": lease_token,
                "error": str(error)[:3000],
            },
            timeout=60,
        )

        logger.warning("Failure reported for job %s", job_id)

    except requests.RequestException as exc:
        logger.error("Could not report job failure: %s", exc)


# --------------------------------------------------
# Process one MRI job
# --------------------------------------------------

def process_job(job):
    (
        scan_id,
        attempt,
        input_key,
        output_prefix,
        lease_token,
    ) = validate_job(job)

    try:
        job_id = str(uuid.UUID(job["job_id"]))
    except (ValueError, TypeError, AttributeError, KeyError):
        raise ValueError("Invalid job ID received from API.")

    logger.info(
        "Starting scan %s | attempt %s",
        scan_id,
        attempt,
    )

    heartbeat = LeaseHeartbeat(job_id, lease_token)
    heartbeat.start()

    try:
        temp_root = PROJECT_ROOT / "data" / "mri_worker_tmp"
        temp_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix=f"{scan_id}-attempt-{attempt}-",
            dir=temp_root,
        ) as temporary_directory:

            work_dir = Path(temporary_directory)
            output_dir = work_dir / "outputs"
            output_dir.mkdir(parents=True, exist_ok=True)

            filename = Path(input_key).name
            input_path = work_dir / filename

            # Download source MRI from private B2 storage.
            logger.info("Downloading MRI input from B2...")
            download_file(input_key, input_path)

            if not input_path.exists() or input_path.stat().st_size == 0:
                raise RuntimeError("Downloaded MRI file is missing or empty.")

            if heartbeat.lease_lost.is_set():
                raise RuntimeError("Worker lost its job lease.")

            # Run local N4 + SynthSeg pipeline.
            logger.info("Running local MRI processing pipeline...")

            report = process(
                scan_id,
                input_path=input_path,
                output_dir=output_dir,
            )

            if not isinstance(report, dict) or report.get("status") != "success":
                raise RuntimeError("MRI processing did not complete successfully.")

            if heartbeat.lease_lost.is_set():
                raise RuntimeError("Worker lost its job lease.")

            # Upload the processing artifacts.
            allowed_outputs = [
                "processing_report.json",
                "volumes.csv",
                "qc.csv",
                "synthseg.nii.gz",
                "t1w_n4.nii.gz",
                "n4_biasfield.nii.gz",
            ]

            required_outputs = {
                "processing_report.json",
                "volumes.csv",
                "qc.csv",
            }

            available_outputs = [
                name for name in allowed_outputs
                if (output_dir / name).is_file()
            ]

            missing = required_outputs - set(available_outputs)

            if missing:
                raise RuntimeError(
                    f"Missing required processing outputs: {sorted(missing)}"
                )

            manifest = []

            logger.info("Uploading MRI processing results to B2...")

            for name in available_outputs:
                if heartbeat.lease_lost.is_set():
                    raise RuntimeError("Worker lost its job lease.")

                local_file = output_dir / name
                object_key = f"{output_prefix}/{name}"

                upload_file(local_file, object_key)
                manifest.append(object_key)

                logger.info("Uploaded: %s", name)

            if heartbeat.lease_lost.is_set():
                raise RuntimeError("Worker lost its job lease.")

            # Tell Render that all outputs are ready.
            logger.info("Submitting job completion...")

            api_post(
                f"/mri/worker/jobs/{job_id}/complete",
                {
                    "worker_id": WORKER_ID,
                    "lease_token": lease_token,
                    "outputs": manifest,
                },
                timeout=180,
            )

            logger.info("Successfully completed scan %s", scan_id)

    except Exception as exc:
        error_details = (
            f"{type(exc).__name__}: {exc}\n"
            f"{traceback.format_exc()[-2200:]}"
        )

        logger.exception("MRI job failed: %s", job_id)

        if not heartbeat.lease_lost.is_set():
            report_failure(job_id, lease_token, error_details)

    finally:
        heartbeat.stop()
        heartbeat.join(timeout=5)


# --------------------------------------------------
# Worker polling loop
# --------------------------------------------------

def main():
    validate_configuration()

    logger.info("NEURAVIA MRI worker started.")
    logger.info("Worker ID: %s", WORKER_ID)
    logger.info("API: %s", API_URL)

    while True:
        try:
            response = api_post(
                "/mri/worker/claim",
                {"worker_id": WORKER_ID},
                timeout=30,
            )

            if response.get("status") == "idle":
                logger.info("No jobs available. Waiting...")
                time.sleep(POLL_SECONDS)
                continue

            if response.get("status") != "claimed":
                logger.warning("Unexpected claim response.")
                time.sleep(POLL_SECONDS)
                continue

            job = response.get("job")

            if not isinstance(job, dict):
                logger.error("Claim response did not contain a valid job.")
                time.sleep(POLL_SECONDS)
                continue

            process_job(job)

        except requests.RequestException as exc:
            logger.error("API connection error: %s", exc)
            time.sleep(30)

        except KeyboardInterrupt:
            logger.info("Worker shutdown requested.")
            break

        except Exception:
            logger.exception("Unexpected worker error.")
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
