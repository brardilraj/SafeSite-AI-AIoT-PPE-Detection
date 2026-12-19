
from pathlib import Path
import argparse

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

YOLO_PATH = (
    PROJECT_DIR / "runs" / "detect" /
    "ppe_yolo" / "weights" / "best.pt"
)

RESNET_PATH = PROJECT_DIR / "models" / "best_resnet18.pth"

OUTPUT_DIR = PROJECT_DIR / "results" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224
YOLO_CONFIDENCE = 0.25


# --------------------------------------------------
# RESNET TRANSFORMATION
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
# LOAD MODELS
# --------------------------------------------------

def load_models():

    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {YOLO_PATH}")

    if not RESNET_PATH.exists():
        raise FileNotFoundError(f"ResNet model not found: {RESNET_PATH}")

    print("Loading YOLO11n...")
    yolo_model = YOLO(str(YOLO_PATH))

    print("Loading ResNet18...")

    checkpoint = torch.load(
        RESNET_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    resnet_model = models.resnet18(weights=None)

    resnet_model.fc = nn.Linear(
        resnet_model.fc.in_features,
        len(class_names)
    )

    resnet_model.load_state_dict(checkpoint["model_state_dict"])
    resnet_model = resnet_model.to(DEVICE)
    resnet_model.eval()

    print("Both models loaded successfully.")
    print("Device:", DEVICE)

    return yolo_model, resnet_model, class_names


# --------------------------------------------------
# RESNET PREDICTION ON A DETECTED CROP
# --------------------------------------------------

def classify_crop(crop, model, class_names):

    if crop is None or crop.size == 0:
        return "Invalid crop", 0.0

    # OpenCV uses BGR; PIL expects RGB.
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_crop)

    tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

    predicted_class = class_names[predicted_index.item()]
    confidence_value = confidence.item()

    return predicted_class, confidence_value


# --------------------------------------------------
# HYBRID PREDICTION
# --------------------------------------------------

def predict(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    yolo_model, resnet_model, class_names = load_models()

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read the input image.")

    print("\nRunning YOLO detection...")

    results = yolo_model.predict(
        source=image,
        conf=YOLO_CONFIDENCE,
        imgsz=640,
        device=0 if DEVICE.type == "cuda" else "cpu",
        verbose=False
    )

    output_image = image.copy()
    detection_count = 0

    print("\n========== HYBRID PREDICTIONS ==========")

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().tolist()
            )

            yolo_class_id = int(box.cls.item())
            yolo_confidence = float(box.conf.item())

            yolo_class_name = result.names[yolo_class_id]

            # Keep coordinates inside image boundaries.
            height, width = image.shape[:2]

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]

            resnet_class, resnet_confidence = classify_crop(
                crop,
                resnet_model,
                class_names
            )

            detection_count += 1

            print(f"\nDetection {detection_count}")
            print(
                f"YOLO: {yolo_class_name} "
                f"({yolo_confidence:.2%})"
            )
            print(
                f"ResNet18: {resnet_class} "
                f"({resnet_confidence:.2%})"
            )

            # Draw bounding box.
            cv2.rectangle(
                output_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Show both model predictions.
            label1 = (
                f"YOLO: {yolo_class_name} "
                f"{yolo_confidence:.2f}"
            )

            label2 = (
                f"ResNet: {resnet_class} "
                f"{resnet_confidence:.2f}"
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.48
            thickness = 1

            (w1, h1), _ = cv2.getTextSize(
                label1, font, font_scale, thickness
            )

            (w2, h2), _ = cv2.getTextSize(
                label2, font, font_scale, thickness
            )

            text_width = max(w1, w2)
            text_height = h1 + h2 + 12

            label_y = max(0, y1 - text_height - 5)

            cv2.rectangle(
                output_image,
                (x1, label_y),
                (min(width - 1, x1 + text_width + 8), y1),
                (0, 255, 0),
                -1
            )

            cv2.putText(
                output_image,
                label1,
                (x1 + 4, label_y + h1 + 2),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )

            cv2.putText(
                output_image,
                label2,
                (x1 + 4, label_y + h1 + h2 + 7),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )

    # Save annotated result.
    output_path = OUTPUT_DIR / f"{image_path.stem}_hybrid.jpg"

    cv2.imwrite(str(output_path), output_image)

    print("\n========================================")
    print("Total detections:", detection_count)
    print("Output saved:", output_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLO11n + ResNet18 hybrid PPE prediction"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    predict(args.source)
