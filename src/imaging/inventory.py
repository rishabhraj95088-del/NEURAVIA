
from pathlib import Path
from collections import Counter
import csv
import hashlib
import zipfile
import tarfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "dataset" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

IMAGE_EXTENSIONS = (
    ".nii", ".nii.gz", ".dcm", ".ima",
    ".nrrd", ".mha", ".mhd"
)

ARCHIVE_EXTENSIONS = (
    ".zip", ".tar", ".tar.gz", ".tgz"
)

METADATA_EXTENSIONS = (
    ".csv", ".tsv", ".xlsx", ".xls"
)

SKIP_DIRS = {
    ".git", ".venv", "node_modules", "__pycache__"
}


def classify_file(name):
    name = name.lower()

    if name.endswith(IMAGE_EXTENSIONS):
        return "image"

    if name.endswith(ARCHIVE_EXTENSIONS):
        return "archive"

    if name.endswith(METADATA_EXTENSIONS):
        return "metadata"

    return None


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_archive(path):
    members = []

    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    if item.is_dir():
                        continue

                    category = classify_file(item.filename)

                    if category:
                        members.append({
                            "member": item.filename,
                            "category": category,
                            "size_mb": round(
                                item.file_size / (1024 * 1024), 3
                            ),
                        })

        elif tarfile.is_tarfile(path):
            with tarfile.open(path, mode="r:*") as archive:
                for item in archive.getmembers():
                    if not item.isfile():
                        continue

                    category = classify_file(item.name)

                    if category:
                        members.append({
                            "member": item.name,
                            "category": category,
                            "size_mb": round(
                                item.size / (1024 * 1024), 3
                            ),
                        })

    except (OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
        print(f"Archive inspection failed: {path.name}: {exc}")

    return members


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    image_records = []
    metadata_records = []
    archive_records = []
    archive_member_records = []

    hashes = {}
    duplicates = []

    total_bytes = 0

    if not RAW_ROOT.exists():
        print(f"Raw directory not found: {RAW_ROOT}")
        return

    for path in RAW_ROOT.rglob("*"):

        if not path.is_file():
            continue

        if any(part in SKIP_DIRS for part in path.parts):
            continue

        category = classify_file(path.name)

        if category is None:
            continue

        try:
            size = path.stat().st_size
            digest = sha256_file(path)
        except OSError as exc:
            print(f"Cannot read {path}: {exc}")
            continue

        relative_path = str(path.relative_to(RAW_ROOT))
        modality = path.relative_to(RAW_ROOT).parts[0]

        total_bytes += size

        if digest in hashes:
            duplicates.append({
                "file": relative_path,
                "duplicate_of": hashes[digest],
                "sha256": digest,
            })
        else:
            hashes[digest] = relative_path

        record = {
            "modality": modality,
            "relative_path": relative_path,
            "size_mb": round(size / (1024 * 1024), 3),
            "sha256": digest,
        }

        if category == "image":
            image_records.append(record)

        elif category == "metadata":
            metadata_records.append(record)

        elif category == "archive":
            archive_records.append(record)

            for member in inspect_archive(path):
                archive_member_records.append({
                    "archive": relative_path,
                    **member,
                })

    def save_csv(filename, records, columns):
        with (REPORT_DIR / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)

    save_csv(
        "imaging_inventory.csv",
        image_records,
        ["modality", "relative_path", "size_mb", "sha256"],
    )

    save_csv(
        "metadata_inventory.csv",
        metadata_records,
        ["modality", "relative_path", "size_mb", "sha256"],
    )

    save_csv(
        "archive_inventory.csv",
        archive_records,
        ["modality", "relative_path", "size_mb", "sha256"],
    )

    save_csv(
        "archive_contents.csv",
        archive_member_records,
        ["archive", "member", "category", "size_mb"],
    )

    save_csv(
        "duplicate_files.csv",
        duplicates,
        ["file", "duplicate_of", "sha256"],
    )

    print("\n========== NEURAVIA DATA INVENTORY ==========")
    print("Image files:", len(image_records))
    print("Metadata files:", len(metadata_records))
    print("Archives:", len(archive_records))
    print("Recognized archive contents:", len(archive_member_records))
    print("Duplicate files:", len(duplicates))
    print(f"Total downloaded size: {total_bytes / (1024 ** 3):.3f} GB")

    print("\nREPORTS")
    print("imaging_inventory.csv")
    print("metadata_inventory.csv")
    print("archive_inventory.csv")
    print("archive_contents.csv")
    print("duplicate_files.csv")
    print("=============================================\n")


if __name__ == "__main__":
    main()
