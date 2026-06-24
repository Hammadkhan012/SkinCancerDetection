import argparse
import shutil
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


CLASS_DESCRIPTIONS = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}


def find_image_entries(zip_file: zipfile.ZipFile):
    entries = {}
    for entry in zip_file.infolist():
        if entry.is_dir():
            continue
        path = Path(entry.filename)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        entries[path.stem] = entry
    return entries


def extract_metadata(zip_file: zipfile.ZipFile):
    with zip_file.open("HAM10000_metadata.csv") as metadata_file:
        return pd.read_csv(metadata_file)


def reset_dataset_dir(dataset_dir: Path):
    for split in ["train", "val", "test"]:
        split_dir = dataset_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for item in split_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            elif item.name != ".gitkeep":
                item.unlink()


def split_metadata(metadata: pd.DataFrame, test_size: float, val_size: float):
    train_val, test = train_test_split(
        metadata,
        test_size=test_size,
        random_state=42,
        stratify=metadata["dx"],
    )
    adjusted_val_size = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=adjusted_val_size,
        random_state=42,
        stratify=train_val["dx"],
    )
    return {"train": train, "val": val, "test": test}


def write_split(zip_file, image_entries, split_name: str, rows: pd.DataFrame, dataset_dir: Path):
    copied = 0
    for row in rows.itertuples(index=False):
        image_id = row.image_id
        label = row.dx
        entry = image_entries.get(image_id)
        if entry is None:
            print(f"Missing image for {image_id}; skipping.")
            continue

        class_dir = dataset_dir / split_name / label
        class_dir.mkdir(parents=True, exist_ok=True)
        output_path = class_dir / f"{image_id}.jpg"

        with zip_file.open(entry) as source, output_path.open("wb") as target:
            shutil.copyfileobj(source, target)
        copied += 1
    return copied


def main():
    parser = argparse.ArgumentParser(description="Prepare HAM10000 Kaggle ZIP for training.")
    parser.add_argument("zip_path", type=Path, help="Path to archive.zip downloaded from Kaggle.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    args = parser.parse_args()

    if not args.zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {args.zip_path}")

    reset_dataset_dir(args.dataset_dir)

    with zipfile.ZipFile(args.zip_path) as zip_file:
        metadata = extract_metadata(zip_file)
        image_entries = find_image_entries(zip_file)
        splits = split_metadata(metadata, args.test_size, args.val_size)

        for split_name, split_rows in splits.items():
            count = write_split(zip_file, image_entries, split_name, split_rows, args.dataset_dir)
            print(f"{split_name}: copied {count} images")

    class_lines = [f"{code}: {description}" for code, description in CLASS_DESCRIPTIONS.items()]
    (args.dataset_dir / "class_descriptions.txt").write_text(
        "\n".join(class_lines),
        encoding="utf-8",
    )
    print("Dataset prepared successfully.")


if __name__ == "__main__":
    main()
