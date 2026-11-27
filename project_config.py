import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

PROJECT_NAME = "NEURAVIA"
MODEL_NAME = "Ridge Regression"
PREDICTION_TARGET = "MDS-UPDRS Part III"
PREDICTION_HORIZON_MONTHS = 12
DATASET_NAME = "PPMI"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Configure locally using NEURAVIA_DATA_DIR.
RAW_DATA_DIR = Path(
    os.environ.get(
        "NEURAVIA_DATA_DIR",
        PROJECT_ROOT / "dataset" / "raw" / "clinical"
    )
).expanduser()


def get_raw_data_file(filename: str) -> Path:
    """Return an existing file from the configured PPMI directory."""
    file_path = RAW_DATA_DIR / filename

    if not file_path.is_file():
        raise FileNotFoundError(
            f"PPMI file not found: {file_path}\n"
            "Set NEURAVIA_DATA_DIR to your PPMI download directory."
        )

    return file_path
