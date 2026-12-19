
from pathlib import Path
import csv
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "dataset" / "resnet_crops"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 20
IMAGE_SIZE = 224
LEARNING_RATE = 0.0001
PATIENCE = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

def load_datasets():

    train_data = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform
    )

    val_data = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=eval_transform
    )

    test_data = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=eval_transform
    )

    if not (
        train_data.class_to_idx ==
        val_data.class_to_idx ==
        test_data.class_to_idx
    ):
        raise ValueError("Class folders differ between dataset splits.")

    print("\nClass mapping:")
    for name, index in train_data.class_to_idx.items():
        print(f"{index}: {name}")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    return train_data, train_loader, val_loader, test_loader


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def get_class_weights(train_data):

    counts = torch.bincount(
        torch.tensor(train_data.targets),
        minlength=len(train_data.classes)
    ).float()

    # Square-root inverse frequency weighting
    weights = torch.sqrt(counts.sum() / (len(counts) * counts))

    print("\nTraining class counts:")
    for name, count, weight in zip(
        train_data.classes, counts, weights
    ):
        print(f"{name}: {int(count)} | weight: {weight:.3f}")

    return weights.to(DEVICE)


# --------------------------------------------------
# TRAINING AND VALIDATION
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None, scaler=None):

    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    progress = tqdm(loader, desc="Training" if training else "Validation")

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def train():

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_data, train_loader, val_loader, test_loader = load_datasets()

    num_classes = len(train_data.classes)

    print("\nLoading pretrained ResNet18...")

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model = model.to(DEVICE)

    class_weights = get_class_weights(train_data)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_f1 = -1.0
    best_state = None
    patience_counter = 0
    history = []

    print("\nStarting ResNet18 training...")

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_f1)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Train Macro F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")
        print(f"Val Macro F1: {val_f1:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1
        })

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

            torch.save({
                "model_state_dict": best_state,
                "class_names": train_data.classes,
                "class_to_idx": train_data.class_to_idx,
                "image_size": IMAGE_SIZE
            }, MODEL_DIR / "best_resnet18.pth")

            print("Best model checkpoint saved!")

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # Save training history
    history_path = RESULTS_DIR / "resnet18_history.csv"

    with open(history_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining completed!")
    print("Best validation macro F1:", round(best_f1, 4))
    print("Model saved:", MODEL_DIR / "best_resnet18.pth")
    print("History saved:", history_path)


if __name__ == "__main__":
    train()
