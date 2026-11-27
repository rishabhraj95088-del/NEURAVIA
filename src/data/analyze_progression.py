
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(
    "dataset/processed/neuravia_clinical_dataset.csv"
)

OUTPUT_PATH = Path(
    "evaluation/progression_analysis.csv"
)

df = pd.read_csv(DATA_PATH)

# Calculate observed score changes
df["SCORE_CHANGE"] = (
    df["TARGET_NP3TOT"] - df["BASELINE_NP3TOT"]
)

# Positive = increased motor score
# Negative = decreased motor score
# Zero = unchanged score

print("=" * 65)
print("NEURAVIA - PROGRESSION ANALYSIS")
print("=" * 65)

print("\nPARTICIPANTS:", len(df))

print("\n1. BASELINE MOTOR SCORE")
print(df["BASELINE_NP3TOT"].describe().round(2))

print("\n2. FUTURE MOTOR SCORE")
print(df["TARGET_NP3TOT"].describe().round(2))

print("\n3. OBSERVED SCORE CHANGE")
print(df["SCORE_CHANGE"].describe().round(2))

print("\n4. DIRECTION OF SCORE CHANGE")

increased = (df["SCORE_CHANGE"] > 0).sum()
decreased = (df["SCORE_CHANGE"] < 0).sum()
unchanged = (df["SCORE_CHANGE"] == 0).sum()

print("Increased:", increased)
print("Decreased:", decreased)
print("Unchanged:", unchanged)

print("\n5. CORRELATIONS")

print(
    "Baseline vs future score:",
    round(
        df["BASELINE_NP3TOT"].corr(
            df["TARGET_NP3TOT"]
        ),
        3
    )
)

print(
    "Baseline vs score change:",
    round(
        df["BASELINE_NP3TOT"].corr(
            df["SCORE_CHANGE"]
        ),
        3
    )
)

print(
    "Follow-up month vs score change:",
    round(
        df["FOLLOWUP_MONTH"].corr(
            df["SCORE_CHANGE"]
        ),
        3
    )
)

print("\n6. SCORE CHANGE BY FOLLOW-UP MONTH")

print(
    df.groupby("FOLLOWUP_MONTH")["SCORE_CHANGE"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
    .to_string()
)

print("\n7. LARGEST SCORE INCREASES")

print(
    df.nlargest(10, "SCORE_CHANGE")[
        [
            "PATNO",
            "BASELINE_NP3TOT",
            "TARGET_NP3TOT",
            "SCORE_CHANGE",
            "FOLLOWUP_MONTH"
        ]
    ].to_string(index=False)
)

print("\n8. LARGEST SCORE DECREASES")

print(
    df.nsmallest(10, "SCORE_CHANGE")[
        [
            "PATNO",
            "BASELINE_NP3TOT",
            "TARGET_NP3TOT",
            "SCORE_CHANGE",
            "FOLLOWUP_MONTH"
        ]
    ].to_string(index=False)
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved:", OUTPUT_PATH)
print("\nPROGRESSION ANALYSIS COMPLETE")
