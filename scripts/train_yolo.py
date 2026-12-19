
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_DIR / "dataset" / "construction-ppe.yaml"


def train_model(epochs, batch_size, image_size):

    print("=" * 55)
    print("AIOT CONSTRUCTION PPE - YOLO TRAINING")
    print("=" * 55)

    # Check CUDA availability
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Please check PyTorch installation."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

    # Check dataset configuration
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    # Load pretrained YOLO11 nano model
    print("\nLoading pretrained YOLO11n model...")
    model = YOLO("yolo11n.pt")

    print("\nStarting training...")

    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=0,
        workers=0,
        project=str(PROJECT_DIR / "runs" / "detect"),
        name="ppe_yolo",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        patience=10,
        save=True,
        plots=True,
        amp=True,
        verbose=True
    )

    print("\nTraining completed!")
    print("Results directory:", results.save_dir)

    best_model = (
        Path(results.save_dir) / "weights" / "best.pt"
    )

    print("Best model:", best_model)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train YOLO for Construction PPE Detection"
    )

    parser.add_argument(
        "--epochs", type=int, default=3
    )

    parser.add_argument(
        "--batch", type=int, default=4
    )

    parser.add_argument(
        "--imgsz", type=int, default=640
    )

    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz
    )
