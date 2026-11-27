from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)


def inspect_csv_files():
    csv_files = list(DATASET_DIR.rglob("*.csv"))

    print(f"\nFound {len(csv_files)} CSV files.")

    if not csv_files:
        print("No CSV files found yet.")
        return

    results = []

    for file in csv_files:
        try:
            df = pd.read_csv(file, nrows=1000)

            print("\n" + "=" * 60)
            print(f"FILE: {file.name}")
            print(f"COLUMNS: {len(df.columns)}")
            print(f"SAMPLE ROWS: {len(df)}")
            print("COLUMN NAMES:")
            print(list(df.columns))

            results.append({
                "file": str(file.relative_to(DATASET_DIR)),
                "columns": len(df.columns),
                "sample_rows": len(df),
                "column_names": ", ".join(map(str, df.columns))
            })

        except Exception as error:
            print(f"Could not inspect {file.name}: {error}")

    report = pd.DataFrame(results)
    report.to_csv(OUTPUT_DIR / "dataset_inventory.csv", index=False)

    print("\nInspection completed.")
    print(f"Report saved to: {OUTPUT_DIR / 'dataset_inventory.csv'}")


if __name__ == "__main__":
    inspect_csv_files()
