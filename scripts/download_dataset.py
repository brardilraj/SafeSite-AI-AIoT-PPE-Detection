
import urllib.request
import zipfile
from pathlib import Path
import yaml

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
ZIP_PATH = DATASET_DIR / "construction-ppe.zip"

# Official Ultralytics Construction-PPE dataset
DATASET_URL = (
    "https://github.com/ultralytics/assets/releases/"
    "download/v0.0.0/construction-ppe.zip"
)

CLASS_NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "none",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots"
]


def download_dataset():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        print("Downloading Construction-PPE dataset...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print("Download completed!")
    else:
        print("Dataset ZIP already exists. Skipping download.")


def extract_dataset():
    print("Extracting dataset...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATASET_DIR)

    print("Extraction completed!")


def find_dataset_root():
    # Find the directory containing images/train and labels/train
    for images_train in DATASET_DIR.rglob("images/train"):
        root = images_train.parent.parent

        if (root / "labels" / "train").exists():
            return root

    raise FileNotFoundError(
        "Could not find images/train and labels/train. "
        "Please check the downloaded ZIP structure."
    )


def create_yaml(dataset_root):
    yaml_path = DATASET_DIR / "construction-ppe.yaml"

    config = {
        "path": str(dataset_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            i: name for i, name in enumerate(CLASS_NAMES)
        }
    }

    with open(yaml_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print("Dataset configuration created:", yaml_path)


def main():
    try:
        download_dataset()
        extract_dataset()

        dataset_root = find_dataset_root()

        create_yaml(dataset_root)

        print("\nDataset setup completed successfully!")
        print("Dataset location:", dataset_root)

        for split in ["train", "val", "test"]:
            image_dir = dataset_root / "images" / split

            if image_dir.exists():
                count = sum(
                    1 for file in image_dir.iterdir()
                    if file.is_file()
                )
                print(f"{split} images: {count}")
            else:
                print(f"WARNING: {split} images folder not found.")

    except Exception as error:
        print("\nDataset setup failed!")
        print("Error:", error)


if __name__ == "__main__":
    main()
