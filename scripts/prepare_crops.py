
from pathlib import Path
import cv2
import yaml
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = DATASET_DIR / "resnet_crops"

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_crops():

    yaml_path = DATASET_DIR / "construction-ppe.yaml"

    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data["names"]

    if isinstance(names, list):
        class_names = names
    else:
        class_names = [names[i] for i in sorted(names)]

    print("Classes:", class_names)

    total_crops = 0

    for split in SPLITS:

        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split

        if not image_dir.exists() or not label_dir.exists():
            print(f"Skipping {split}: folder missing")
            continue

        print(f"\nPreparing {split} crops...")

        for class_name in class_names:
            (OUTPUT_DIR / split / class_name).mkdir(
                parents=True, exist_ok=True
            )

        image_files = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        split_count = 0

        for image_path in tqdm(image_files):

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            with open(label_path, "r", encoding="utf-8") as file:
                lines = file.readlines()

            for index, line in enumerate(lines):

                parts = line.strip().split()

                if len(parts) < 5:
                    continue

                class_id = int(float(parts[0]))

                if not 0 <= class_id < len(class_names):
                    continue

                x_center, y_center, box_width, box_height = map(
                    float, parts[1:5]
                )

                x1 = max(0, int((x_center - box_width / 2) * width))
                y1 = max(0, int((y_center - box_height / 2) * height))
                x2 = min(width, int((x_center + box_width / 2) * width))
                y2 = min(height, int((y_center + box_height / 2) * height))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                class_name = class_names[class_id]

                save_dir = OUTPUT_DIR / split / class_name
                save_path = save_dir / f"{image_path.stem}_{index}.jpg"

                if cv2.imwrite(str(save_path), crop):
                    split_count += 1
                    total_crops += 1

        print(f"{split} crops generated: {split_count}")

    print("\nCrop preparation completed!")
    print("Total crops generated:", total_crops)
    print("Crops saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_crops()
