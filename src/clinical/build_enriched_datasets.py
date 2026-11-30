
import os
import pandas as pd
from pathlib import Path

DATA = Path(os.environ["NEURAVIA_DATA_DIR"])
OUT = Path("dataset/processed")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "AGE_AT_VISIT": ("Age_at_visit_24Nov2026.csv", False),
    "NP1RTOT": ("MDS-UPDRS_Part_I_24Nov2026.csv", True),
    "NP2PTOT": ("MDS_UPDRS_Part_II__Patient_Questionnaire_24Nov2026.csv", True),
    "NP4TOT": ("MDS-UPDRS_Part_IV__Motor_Complications_24Nov2026.csv", True),
    "MSEADLG": ("Modified_Schwab___England_Activities_of_Daily_Living_24Nov2026.csv", True),
}

def month_period(series, fmt):
    return pd.to_datetime(
        series, format=fmt, errors="coerce"
    ).dt.to_period("M")


def build_dataset(horizon):
    source_path = OUT / (
        f"neuravia_longitudinal_dataset_{horizon}m_v1.csv"
    )
    df = pd.read_csv(source_path)

    df["MATCH_EVENT_ID"] = df["BASELINE_EVENT_ID"].replace({
        "BL+SC": "BL"
    })

    df["BASELINE_PERIOD"] = month_period(
        df["BASELINE_MONTH"], "%Y-%m"
    )

    # Add baseline clinical assessment features.
    for feature, (filename, has_date) in SOURCES.items():
        src = pd.read_csv(DATA / filename, low_memory=False)
                # Restrict source records to the cohort's required baseline events.
        if not has_date:
            src = src[
                src["PATNO"].isin(df["PATNO"]) &
                src["EVENT_ID"].isin(df["MATCH_EVENT_ID"])
            ].copy()

        if has_date:
            src["MATCH_PERIOD"] = month_period(
                src["INFODT"], "%m/%Y"
            )

            src = src[
                ["PATNO", "EVENT_ID", "MATCH_PERIOD", feature]
            ].copy()

            merged = df[
                ["PATNO", "MATCH_EVENT_ID", "BASELINE_PERIOD"]
            ].merge(
                src,
                left_on=[
                    "PATNO", "MATCH_EVENT_ID", "BASELINE_PERIOD"
                ],
                right_on=[
                    "PATNO", "EVENT_ID", "MATCH_PERIOD"
                ],
                how="left",
                validate="one_to_one"
            )
        else:
            src = src[
                ["PATNO", "EVENT_ID", feature]
            ].copy()

            merged = df[
                ["PATNO", "MATCH_EVENT_ID"]
            ].merge(
                src,
                left_on=["PATNO", "MATCH_EVENT_ID"],
                right_on=["PATNO", "EVENT_ID"],
                how="left",
                validate="one_to_one"
            )

        df[feature] = merged[feature].values

    # Add disease duration using diagnosis history available by baseline.
    dx = pd.read_csv(
        DATA / "PD_Diagnosis_History_24Nov2026.csv",
        low_memory=False
    )

    dx["DX_PERIOD"] = month_period(dx["INFODT"], "%m/%Y")
    dx["SX_PERIOD"] = month_period(dx["SXDT"], "%m/%Y")

    dx = dx.merge(
        df[["PATNO", "BASELINE_PERIOD"]],
        on="PATNO",
        how="inner"
    )

    dx = dx[
        dx["DX_PERIOD"].notna() &
        (dx["DX_PERIOD"] <= dx["BASELINE_PERIOD"])
    ].copy()

    # Use the latest eligible diagnosis-history record.
    dx = dx.sort_values("DX_PERIOD")
    dx = dx.drop_duplicates("PATNO", keep="last")

    dx["DISEASE_DURATION_MONTHS"] = (
        (dx["BASELINE_PERIOD"].dt.year - dx["SX_PERIOD"].dt.year) * 12
        + dx["BASELINE_PERIOD"].dt.month
        - dx["SX_PERIOD"].dt.month
    )

    dx.loc[
        dx["SX_PERIOD"].isna() |
        (dx["DISEASE_DURATION_MONTHS"] < 0),
        "DISEASE_DURATION_MONTHS"
    ] = float("nan")

    df = df.merge(
        dx[["PATNO", "DISEASE_DURATION_MONTHS"]],
        on="PATNO",
        how="left",
        validate="one_to_one"
    )

    df.drop(
        columns=["MATCH_EVENT_ID", "BASELINE_PERIOD"],
        inplace=True
    )

    # Preserve participant count and target integrity.
    assert len(df) == len(pd.read_csv(source_path))
    assert df["PATNO"].is_unique
    assert df["TARGET_NP3TOT"].notna().all()

    output = OUT / (
        f"neuravia_longitudinal_dataset_{horizon}m_enriched_v1.csv"
    )

    df.to_csv(output, index=False)

    features = [
        "AGE_AT_VISIT",
        "DISEASE_DURATION_MONTHS",
        "NP1RTOT",
        "NP2PTOT",
        "NP4TOT",
        "MSEADLG",
    ]

    print(f"\n{'=' * 60}")
    print(f"COMPLETED: {horizon}-MONTH ENRICHED DATASET")
    print("Output:", output)
    print("Participants:", len(df))
    print("\nFeature coverage:")

    for feature in features:
        print(
            f"{feature}: {df[feature].notna().sum()}/{len(df)} "
            f"({df[feature].notna().mean() * 100:.1f}%)"
        )

    print("\nDisease duration summary:")
    print(df["DISEASE_DURATION_MONTHS"].describe())

    print("\nDataset shape:", df.shape)


if __name__ == "__main__":
    build_dataset(24)
    build_dataset(36)
