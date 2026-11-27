
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = ROOT / "dataset/raw"
REPORT_DIR = ROOT / "reports"

OUTPUT_FILE = REPORT_DIR / "metadata_validation_report.csv"

# Common PPMI metadata field names and alternatives.
ALIASES = {
    "PATNO": ["PATNO", "SUBJECT_ID", "PARTICIPANT_ID"],
    "IMAGE_ID": ["IMAGE_ID", "IMG_ID", "SCAN_ID"],
    "ACQ_DATE": ["ACQ_DATE", "ACQUISITION_DATE", "SCANDATE"],
    "EVENT_ID": ["EVENT_ID", "VISIT", "VISIT_ID"],
    "MODALITY": ["MODALITY", "MODALITY_TYPE"],
    "TRACER": ["TRACER", "RADIOPHARMACEUTICAL"],
}


def find_column(columns, alternatives):
    lookup = {str(col).strip().upper(): col for col in columns}

    for candidate in alternatives:
        if candidate in lookup:
            return lookup[candidate]

    return None


def validate_file(path):
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, low_memory=False)

        elif path.suffix.lower() == ".tsv":
            df = pd.read_csv(path, sep="\t", low_memory=False)

        elif path.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(path)

        else:
            return None

        result = {
            "file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "columns": len(df.columns),
            "status": "OK",
            "PATNO_column": "",
            "IMAGE_ID_column": "",
            "ACQ_DATE_column": "",
            "EVENT_ID_column": "",
            "MODALITY_column": "",
            "TRACER_column": "",
            "missing_PATNO": "",
            "duplicate_rows": "",
            "error": "",
        }

        found = {}

        for field, aliases in ALIASES.items():
            column = find_column(df.columns, aliases)
            found[field] = column

            result[f"{field}_column"] = (
                str(column) if column is not None else ""
            )

        if found["PATNO"] is not None:
            result["missing_PATNO"] = int(
                df[found["PATNO"]].isna().sum()
            )

        result["duplicate_rows"] = int(df.duplicated().sum())

        if found["PATNO"] is None:
            result["status"] = "NO_PARTICIPANT_ID"

        return result

    except Exception as exc:
        return {
            "file": str(path.relative_to(ROOT)),
            "rows": 0,
            "columns": 0,
            "status": "ERROR",
            "PATNO_column": "",
            "IMAGE_ID_column": "",
            "ACQ_DATE_column": "",
            "EVENT_ID_column": "",
            "MODALITY_column": "",
            "TRACER_column": "",
            "missing_PATNO": "",
            "duplicate_rows": "",
            "error": str(exc),
        }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    supported = {".csv", ".tsv", ".xlsx", ".xls"}

    files = [
        path for path in RAW_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in supported
    ]

    results = []

    print("Found metadata files:", len(files))

    for path in files:
        print("Validating:", path.name)

        result = validate_file(path)

        if result is not None:
            results.append(result)

    columns = [
        "file", "rows", "columns", "status",
        "PATNO_column", "IMAGE_ID_column",
        "ACQ_DATE_column", "EVENT_ID_column",
        "MODALITY_column", "TRACER_column",
        "missing_PATNO", "duplicate_rows", "error"
    ]

    report = pd.DataFrame(results, columns=columns)
    report.to_csv(OUTPUT_FILE, index=False)

    print("\n========== METADATA VALIDATION ==========")
    print("Files checked:", len(results))
    print("Valid:", sum(r["status"] == "OK" for r in results))
    print("Missing participant ID:",
          sum(r["status"] == "NO_PARTICIPANT_ID" for r in results))
    print("Errors:", sum(r["status"] == "ERROR" for r in results))
    print("Report:", OUTPUT_FILE)
    print("=========================================\n")


if __name__ == "__main__":
    main()
