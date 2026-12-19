
from pathlib import Path
import argparse
import csv

import cv2

from predict_hybrid import (
    load_models,
    classify_crop,
    DEVICE,
    YOLO_CONFIDENCE,
    OUTPUT_DIR
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_folder(source_dir):

    source_dir = Path(source_dir)

    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {source_dir}")

    image_files = [
        p for p in source_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        print("No images found in the selected folder.")
        return

    print("Total images:", len(image_files))

    yolo_model, resnet_model, class_names = load_models()

    csv_path = OUTPUT_DIR / "hybrid_batch_report.csv"
    all_rows = []

    for image_path in image_files:

        print(f"\nProcessing: {image_path.name}")

        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read image. Skipping.")
            continue

        height, width = image.shape[:2]
        output_image = image.copy()

        results = yolo_model.predict(
            source=image,
            conf=YOLO_CONFIDENCE,
            imgsz=640,
            device=0 if DEVICE.type == "cuda" else "cpu",
            verbose=False
        )

        detection_count = 0

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].cpu().tolist()
                )

                yolo_id = int(box.cls.item())
                yolo_conf = float(box.conf.item())
                yolo_name = result.names[yolo_id]

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image[y1:y2, x1:x2]

                resnet_name, resnet_conf = classify_crop(
                    crop,
                    resnet_model,
                    class_names
                )

                detection_count += 1

                agreement = yolo_name == resnet_name

                all_rows.append({
                    "image": image_path.name,
                    "detection": detection_count,
                    "yolo_class": yolo_name,
                    "yolo_confidence": round(yolo_conf, 4),
                    "resnet_class": resnet_name,
                    "resnet_confidence": round(resnet_conf, 4),
                    "models_agree": agreement
                })

                label = (
                    f"YOLO: {yolo_name} {yolo_conf:.2f} | "
                    f"ResNet: {resnet_name} {resnet_conf:.2f}"
                )

                cv2.rectangle(
                    output_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Keep label within the image.
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.42
                thickness = 1

                (text_w, text_h), _ = cv2.getTextSize(
                    label, font, scale, thickness
                )

                label_y = max(0, y1 - text_h - 8)

                cv2.rectangle(
                    output_image,
                    (x1, label_y),
                    (min(width - 1, x1 + text_w + 6), y1),
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    output_image,
                    label,
                    (x1 + 3, max(text_h, y1 - 5)),
                    font,
                    scale,
                    (0, 0, 0),
                    thickness
                )

        output_path = OUTPUT_DIR / f"{image_path.stem}_hybrid.jpg"

        cv2.imwrite(str(output_path), output_image)

        print("Detections:", detection_count)
        print("Saved:", output_path)

    # Save all predictions to CSV.
    if all_rows:

        with open(
            csv_path, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=all_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(all_rows)

    print("\n========== BATCH COMPLETED ==========")
    print("Images processed:", len(image_files))
    print("Total detections:", len(all_rows))
    print("CSV report:", csv_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True,
        help="Folder containing input images"
    )

    args = parser.parse_args()

    process_folder(args.source)
