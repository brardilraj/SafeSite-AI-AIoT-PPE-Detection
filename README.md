<div align="center">

# SafeSite AI — AIoT PPE Detection

**Two-stage hybrid Personal Protective Equipment (PPE) detection using YOLO11n and ResNet18 with an interactive Streamlit web app.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Supported-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11n](https://img.shields.io/badge/Detector-YOLO11n-00FFFF?logoColor=black)
![ResNet18](https://img.shields.io/badge/Classifier-ResNet18-76B900)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## Overview

**SafeSite AI** is an AIoT-oriented computer vision system built to detect and verify **Personal Protective Equipment (PPE)** compliance on construction sites. Instead of relying solely on a single-stage detector, it combines:

1. **YOLO11n (Object Detection)** — rapidly localizes workers and PPE items in full `640×640` construction-site images.
2. **ResNet18 (Crop Verification / Classification)** — re-classifies each detected bounding-box crop (`224×224`) across all 11 PPE categories to provide a second-stage confidence score and dual-label verification.

An interactive **Streamlit** dashboard wraps the hybrid pipeline so users can upload site photos and immediately inspect annotated predictions, bounding boxes, and model confidence scores.

---

## Architecture

```mermaid
flowchart LR
    A["Input Image"] --> B["YOLO11n Detector (640x640)"]
    B --> C["Bounding Boxes & Initial Labels (conf >= 0.25)"]
    C --> D["Crop Extraction (224x224)"]
    D --> E["ResNet18 Classifier"]
    E --> F["Dual-Verified Annotated Output"]
    F --> G["Streamlit Web App / Saved Image"]
```

<p align="center">
  <img src="report/figures/pipeline.png" alt="Hybrid PPE Detection Pipeline" width="85%">
</p>

---

## Key Features

- **Hybrid Two-Stage Pipeline** — pairs fast YOLO11n localization with fine-grained ResNet18 crop classification (`scripts/predict_hybrid.py`).
- **11 Construction-Site Classes** — detects both compliant gear and missing-PPE violations:
  - *Compliant / Object*: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `none`
  - *Violations*: `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`
- **Interactive Web Interface** — upload `.jpg`, `.jpeg`, or `.png` images in Streamlit (`app.py`), run hybrid inference, and view annotated results side by side.
- **Batch Inference & Benchmarking** — dedicated scripts for batch prediction, GPU checks, model evaluation, and per-stage latency profiling.
- **Full Evaluation Suite** — automated confusion matrices, per-class metrics, training curves, and latency comparisons saved to `results/` and `report/figures/`.

---

## Dataset

This project uses the official **Ultralytics Construction-PPE dataset**, downloaded and configured automatically via `scripts/download_dataset.py`.

| Split | Class Instances (11 classes) |
| :--- | :---: |
| **Train** | 9,158 |
| **Validation** | 1,172 |
| **Test** | 1,251 |

<p align="center">
  <img src="report/figures/class_distribution.png" alt="Dataset Class Distribution" width="80%">
</p>

---

## Performance & Benchmarks

All metrics below are generated directly from the repository's evaluation scripts and stored under `results/metrics/`.

### YOLO11n Object Detection

| Split | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Validation** | 0.6119 | 0.5213 | 0.5494 | 0.2722 |
| **Test** | 0.5905 | 0.4960 | 0.5055 | 0.2591 |

### ResNet18 Crop Classification (Test Set)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **87.61%** |
| **Macro Precision** | 0.7851 |
| **Macro Recall** | 0.7828 |
| **Macro F1-score** | 0.7814 |

### Inference Latency Comparison

| Model | Input Size | Samples | Mean (ms) | Median (ms) | P95 (ms) | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11n** | `640×640` full image | 141 | 12.61 ms | 9.82 ms | 16.13 ms | ~79.3 img/s |
| **ResNet18** | `224×224` object crop | 1,251 | 2.22 ms | 2.00 ms | 3.44 ms | ~451.4 crops/s |

<p align="center">
  <img src="report/figures/hybrid_and_latency.png" alt="Hybrid Performance and Latency Comparison" width="85%">
</p>

---

## Visual Results

<p align="center">
  <img src="report/figures/gt_vs_pred.jpg" alt="Ground Truth vs Hybrid Predictions" width="85%">
</p>

<details>
<summary><b>View Training Curves, Per-Class mAP & Confusion Matrix</b></summary>

<br>

<p align="center">
  <img src="report/figures/yolo_per_class_map.png" alt="YOLO Per-Class mAP" width="80%">
</p>

<p align="center">
  <img src="report/figures/resnet_training_curves.png" alt="ResNet18 Training Curves" width="80%">
</p>

<p align="center">
  <img src="results/graphs/resnet18_confusion_matrix.png" alt="ResNet18 Confusion Matrix" width="75%">
</p>

</details>

---

## Project Structure

```text
├── app.py                        # Streamlit web application for hybrid PPE detection
├── requirements.txt              # Core Python dependencies
├── yolo11n.pt                    # Pretrained YOLO11n base weights
├── models/
│   └── best_resnet18.pth         # Trained ResNet18 classifier checkpoint
├── scripts/
│   ├── check_gpu.py              # Verify CUDA / PyTorch GPU availability
│   ├── download_dataset.py       # Download & configure Construction-PPE dataset
│   ├── prepare_crops.py          # Extract labeled bounding-box crops for ResNet18
│   ├── train_yolo.py             # Train YOLO11n detector
│   ├── train_resnet.py           # Train ResNet18 crop classifier
│   ├── evaluate_yolo.py          # Evaluate YOLO11n on val/test splits
│   ├── evaluate_resnet.py        # Evaluate ResNet18 and export confusion matrix
│   ├── predict_hybrid.py         # Single-image YOLO11n + ResNet18 inference
│   ├── predict_hybrid_batch.py   # Batch hybrid inference
│   ├── benchmark_inference.py    # Latency and throughput benchmarking
│   └── report_analysis.py        # Generate analysis figures and summary metrics
├── results/
│   ├── graphs/                   # Saved evaluation plots
│   ├── metrics/                  # CSV evaluation & benchmark tables
│   ├── predictions/              # Annotated output images
│   └── uploads/                  # Uploaded images from the Streamlit app
├── runs/                         # Ultralytics YOLO training/eval artifacts
└── report/                       # Figures, data exports, and generated report
```

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/brardilraj/SafeSite-AI-AIoT-PPE-Detection.git
cd SafeSite-AI-AIoT-PPE-Detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** For GPU acceleration, install the CUDA-enabled build of PyTorch/TorchVision matching your system from [pytorch.org](https://pytorch.org/get-started/locally/). You can verify GPU detection with:
> ```bash
> python scripts/check_gpu.py
> ```

### 3. Run the Streamlit Web App

```bash
streamlit run app.py
```

Upload a construction-site image (`.jpg`, `.jpeg`, `.png`) and click **Run PPE Detection** to see the dual-verified output.

---

## Reproducing the Training Pipeline

If you want to download the dataset and train both models from scratch:

```bash
# 1. Download and extract the Construction-PPE dataset
python scripts/download_dataset.py

# 2. Train YOLO11n detector (CUDA GPU required)
python scripts/train_yolo.py --epochs 50 --batch 8 --imgsz 640

# 3. Extract object crops from ground-truth bounding boxes
python scripts/prepare_crops.py

# 4. Train ResNet18 classifier
python scripts/train_resnet.py

# 5. Evaluate both models & benchmark latency
python scripts/evaluate_yolo.py
python scripts/evaluate_resnet.py
python scripts/benchmark_inference.py
```

### Single-Image CLI Inference

```bash
python scripts/predict_hybrid.py --source path/to/image.jpg
```

Annotated outputs are saved to `results/predictions/<image_name>_hybrid.jpg`.

---

## Tech Stack

- **Object Detection:** [Ultralytics YOLO11n](https://docs.ultralytics.com/)
- **Image Classification:** [PyTorch](https://pytorch.org/) / TorchVision ResNet18
- **Computer Vision & Image Processing:** OpenCV, Pillow
- **Web Interface:** Streamlit
- **Analysis & Visualization:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn

---

## Acknowledgements

- **Dataset:** [Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/)
- **Detection Framework:** [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)

---

## License

This project is licensed under the [MIT License](LICENSE).
