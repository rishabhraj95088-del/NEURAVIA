from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "left cerebral white matter",
    "left cerebral cortex",
    "left lateral ventricle",
    "left inferior lateral ventricle",
    "left cerebellum white matter",
    "left cerebellum cortex",
    "left thalamus",
    "left caudate",
    "left putamen",
    "left pallidum",
    "3rd ventricle",
    "4th ventricle",
    "brain-stem",
    "left hippocampus",
    "left amygdala",
    "csf",
    "left accumbens area",
    "left ventral DC",
    "right cerebral white matter",
    "right cerebral cortex",
    "right lateral ventricle",
    "right inferior lateral ventricle",
    "right cerebellum white matter",
    "right cerebellum cortex",
    "right thalamus",
    "right caudate",
    "right putamen",
    "right pallidum",
    "right hippocampus",
    "right amygdala",
    "right accumbens area",
    "right ventral DC",
]


def extract_features(volumes_csv: Path) -> dict:
    volumes_csv = Path(volumes_csv)

    if not volumes_csv.is_file():
        raise FileNotFoundError(volumes_csv)

    df = pd.read_csv(volumes_csv)

    if len(df) != 1:
        raise ValueError("Expected exactly one SynthSeg volume row.")

    row = df.iloc[0]

    required = ["total intracranial", *FEATURE_NAMES]
    missing = [name for name in required if name not in df.columns]

    if missing:
        raise ValueError(f"Missing SynthSeg columns: {missing}")

    icv = float(row["total intracranial"])

    if not np.isfinite(icv) or icv <= 0:
        raise ValueError("Invalid total intracranial volume.")

    features = {}

    for name in FEATURE_NAMES:
        raw_volume = float(row[name])

        if not np.isfinite(raw_volume) or raw_volume < 0:
            raise ValueError(f"Invalid volume for {name}")

        features[f"{name}_normalized"] = raw_volume / icv

    if len(features) != 32:
        raise RuntimeError("Expected exactly 32 MRI features.")

    values = np.asarray(list(features.values()), dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Extracted features contain invalid values.")

    return features


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--volumes", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    features = extract_features(Path(args.volumes))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(features, indent=2))

    print("MRI feature extraction successful.")
    print("Features extracted:", len(features))
    print("Saved:", output)
