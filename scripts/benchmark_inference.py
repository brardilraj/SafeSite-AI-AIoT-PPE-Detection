
from pathlib import Path
import csv
import time
import statistics

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

YOLO_PATH = (
    PROJECT_DIR / "runs" / "detect" /
    "ppe_yolo" / "weights" / "best.pt"
)

RESNET_PATH = PROJECT_DIR / "models" / "best_resnet18.pth"

YOLO_TEST_DIR = PROJECT_DIR / "dataset" / "images" / "test"
RESNET_TEST_DIR = PROJECT_DIR / "dataset" / "resnet_crops" / "test"

RESULTS_DIR = PROJECT_DIR / "results" / "metrics"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224
YOLO_SIZE = 640
YOLO_CONFIDENCE = 0.25
WARMUP_RUNS = 5


# --------------------------------------------------
# CUDA SYNCHRONIZATION
# --------------------------------------------------

def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------
# RESNET PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD RESNET
# --------------------------------------------------

def load_resnet():

    checkpoint = torch.load(
        RESNET_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# TIMING STATISTICS
# --------------------------------------------------

def calculate_statistics(times):

    return {
        "samples": len(times),
        "average_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[
            min(len(times) - 1, int(0.95 * len(times)))
        ],
        "throughput_per_second": 1000 / statistics.mean(times)
    }


# --------------------------------------------------
# YOLO BENCHMARK
# --------------------------------------------------

def benchmark_yolo():

    print("\nLoading YOLO11n...")
    model = YOLO(str(YOLO_PATH))

    image_paths = sorted([
        p for p in YOLO_TEST_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_paths:
        raise RuntimeError("No YOLO test images found.")

    images = []

    for path in image_paths:
        image = cv2.imread(str(path))

        if image is not None:
            images.append(image)

    if not images:
        raise RuntimeError("Could not read YOLO test images.")

    print("YOLO test images:", len(images))

    # Warm-up runs
    print("Warming up YOLO...")

    for image in images[:min(WARMUP_RUNS, len(images))]:
        model.predict(
            source=image,
            conf=YOLO_CONFIDENCE,
            imgsz=YOLO_SIZE,
            device=0 if DEVICE.type == "cuda" else "cpu",
            verbose=False
        )

    synchronize()

    # Actual measurement
    times = []

    print("Measuring YOLO inference...")

    for index, image in enumerate(images):

        synchronize()
        start = time.perf_counter()

        model.predict(
            source=image,
            conf=YOLO_CONFIDENCE,
            imgsz=YOLO_SIZE,
            device=0 if DEVICE.type == "cuda" else "cpu",
            verbose=False
        )

        synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        times.append(elapsed)

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(images)} images")

    return calculate_statistics(times)


# --------------------------------------------------
# RESNET BENCHMARK
# --------------------------------------------------

def benchmark_resnet():

    print("\nLoading ResNet18...")
    model = load_resnet()

    if not RESNET_TEST_DIR.exists():
        raise RuntimeError("ResNet test crop directory not found.")

    image_paths = sorted([
        p for p in RESNET_TEST_DIR.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_paths:
        raise RuntimeError("No ResNet test crops found.")

    print("ResNet test crops:", len(image_paths))

    # Load images before timing so disk reading is excluded.
    pil_images = []

    for path in image_paths:
        try:
            pil_images.append(Image.open(path).convert("RGB"))
        except Exception:
            continue

    if not pil_images:
        raise RuntimeError("Could not read ResNet test crops.")

    tensors = [
        transform(image).unsqueeze(0).to(DEVICE)
        for image in pil_images
    ]

    # Warm-up runs
    print("Warming up ResNet18...")

    with torch.inference_mode():
        for tensor in tensors[:min(WARMUP_RUNS, len(tensors))]:
            model(tensor)

    synchronize()

    # Actual measurement
    times = []

    print("Measuring ResNet18 inference...")

    with torch.inference_mode():

        for index, tensor in enumerate(tensors):

            synchronize()
            start = time.perf_counter()

            model(tensor)

            synchronize()
            elapsed = (time.perf_counter() - start) * 1000

            times.append(elapsed)

            if (index + 1) % 200 == 0:
                print(
                    f"Processed {index + 1}/{len(tensors)} crops"
                )

    return calculate_statistics(times)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(yolo_stats, resnet_stats):

    output_path = RESULTS_DIR / "inference_time_comparison.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Input",
            "Samples",
            "Average Time (ms)",
            "Median Time (ms)",
            "P95 Time (ms)",
            "Throughput (per second)"
        ])

        writer.writerow([
            "YOLO11n",
            "Full image (640x640)",
            yolo_stats["samples"],
            yolo_stats["average_ms"],
            yolo_stats["median_ms"],
            yolo_stats["p95_ms"],
            yolo_stats["throughput_per_second"]
        ])

        writer.writerow([
            "ResNet18",
            "One object crop (224x224)",
            resnet_stats["samples"],
            resnet_stats["average_ms"],
            resnet_stats["median_ms"],
            resnet_stats["p95_ms"],
            resnet_stats["throughput_per_second"]
        ])

    print("\nResults saved to:", output_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"YOLO model missing: {YOLO_PATH}")

    if not RESNET_PATH.exists():
        raise FileNotFoundError(f"ResNet model missing: {RESNET_PATH}")

    print("======================================")
    print("AIOT PPE MODEL INFERENCE BENCHMARK")
    print("======================================")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    yolo_stats = benchmark_yolo()
    resnet_stats = benchmark_resnet()

    print("\n========== INFERENCE TIME RESULTS ==========")

    for name, stats in [
        ("YOLO11n", yolo_stats),
        ("ResNet18", resnet_stats)
    ]:
        print(f"\n{name}")
        print("Samples:", stats["samples"])
        print(f"Average: {stats['average_ms']:.3f} ms")
        print(f"Median:  {stats['median_ms']:.3f} ms")
        print(f"P95:     {stats['p95_ms']:.3f} ms")
        print(
            f"Throughput: "
            f"{stats['throughput_per_second']:.2f} per second"
        )

    save_results(yolo_stats, resnet_stats)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
