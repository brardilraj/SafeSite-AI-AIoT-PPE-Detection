
from pathlib import Path
import csv

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = PROJECT_DIR / "dataset" / "resnet_crops" / "test"
MODEL_PATH = PROJECT_DIR / "models" / "best_resnet18.pth"

RESULTS_DIR = PROJECT_DIR / "results" / "metrics"
GRAPHS_DIR = PROJECT_DIR / "results" / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 16
IMAGE_SIZE = 224


# --------------------------------------------------
# TRANSFORMATIONS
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
# EVALUATION
# --------------------------------------------------

def evaluate():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Device:", DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]
    num_classes = len(class_names)

    test_data = datasets.ImageFolder(
        TEST_DIR,
        transform=transform
    )

    if test_data.classes != class_names:
        raise ValueError(
            "Test dataset class order does not match saved model classes."
        )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating ResNet18 on test dataset...")

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    recall = recall_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    f1 = f1_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")

    # --------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_dict = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_path = RESULTS_DIR / "resnet18_classification_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Class", "Precision", "Recall", "F1-score", "Support"
        ])

        for class_name in class_names:
            row = report_dict[class_name]

            writer.writerow([
                class_name,
                row["precision"],
                row["recall"],
                row["f1-score"],
                row["support"]
            ])

    # --------------------------------------------------
    # OVERALL METRICS CSV
    # --------------------------------------------------

    metrics_path = RESULTS_DIR / "resnet18_test_metrics.csv"

    with open(metrics_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Accuracy", accuracy])
        writer.writerow(["Macro Precision", precision])
        writer.writerow(["Macro Recall", recall])
        writer.writerow(["Macro F1-score", f1])

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(num_classes))
    )

    plt.figure(figsize=(13, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title("ResNet18 - Test Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = GRAPHS_DIR / "resnet18_confusion_matrix.png"

    plt.savefig(cm_path, dpi=300)
    plt.close()

    print("\nEvaluation completed successfully!")

    print("Metrics:", metrics_path)
    print("Classification report:", report_path)
    print("Confusion matrix:", cm_path)


if __name__ == "__main__":
    evaluate()
