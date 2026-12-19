
from pathlib import Path
import csv
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR / "runs" / "detect" /
    "ppe_yolo" / "weights" / "best.pt"
)

DATASET_YAML = PROJECT_DIR / "dataset" / "construction-ppe.yaml"

RESULTS_DIR = PROJECT_DIR / "results" / "metrics"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Loading trained YOLO model...")
    model = YOLO(str(MODEL_PATH))

    all_results = []

    for split in ["val", "test"]:

        print(f"\nEvaluating on {split} dataset...")

        metrics = model.val(
            data=str(DATASET_YAML),
            split=split,
            imgsz=640,
            batch=2,
            device=0,
            workers=0,
            plots=True,
            project=str(PROJECT_DIR / "runs" / "detect"),
            name=f"evaluation_{split}",
            exist_ok=True
        )

        row = {
            "Dataset": split,
            "Precision": float(metrics.box.mp),
            "Recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map)
        }

        all_results.append(row)

        print("\nEvaluation results:")
        for key, value in row.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    csv_path = RESULTS_DIR / "yolo_metrics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\nEvaluation completed!")
    print("Metrics saved to:", csv_path)


if __name__ == "__main__":
    evaluate()
