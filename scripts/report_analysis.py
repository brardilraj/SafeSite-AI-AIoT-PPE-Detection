"""
Collects every number, table and chart used in the project report.

Re-runs the YOLO11n and ResNet-18 test evaluations (per-class metrics,
confusion matrices), audits the split for duplicate frames, runs a
same-object comparison of both models, and writes everything to report/data.
"""

from pathlib import Path
import json
import math
import platform
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from ultralytics import YOLO
import ultralytics
import torchvision
import sklearn

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "dataset"
OUT = PROJECT / "report" / "data"
FIG = PROJECT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

YOLO_PATH = PROJECT / "runs" / "detect" / "ppe_yolo" / "weights" / "best.pt"
RESNET_PATH = PROJECT / "models" / "best_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["helmet", "gloves", "vest", "boots", "goggles", "none", "Person",
           "no_helmet", "no_goggle", "no_gloves", "no_boots"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUMMARY = {}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#1f5fa8", "#e07b24", "#8a8a8a"


def images(split):
    return sorted(p for p in (DATA / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT)


def read_labels(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                rows.append((int(float(parts[0])), *map(float, parts[1:5])))
    return rows


# --------------------------------------------------------------- environment
def environment():
    env = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "sklearn": sklearn.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        if torch.cuda.is_available() else 0,
        "yolo_ckpt_mb": round(YOLO_PATH.stat().st_size / 1e6, 2),
        "resnet_ckpt_mb": round(RESNET_PATH.stat().st_size / 1e6, 2),
    }
    SUMMARY["environment"] = env
    print(json.dumps(env, indent=2))


# --------------------------------------------------------------- dataset
def dataset_stats():
    rows, split_info = [], {}
    for split in ["train", "val", "test"]:
        imgs = images(split)
        stems = {p.stem for p in imgs}
        label_files = list((DATA / "labels" / split).glob("*.txt"))
        orphan = [f for f in label_files if f.stem not in stems]
        counts = Counter()
        objects = 0
        for p in imgs:
            for c, *_ in read_labels(DATA / "labels" / split / f"{p.stem}.txt"):
                counts[c] += 1
                objects += 1
        crops = Counter({c: len(list((DATA / "resnet_crops" / split / c).glob("*")))
                         for c in CLASSES})
        split_info[split] = {"images": len(imgs), "label_files": len(label_files),
                             "orphan_labels": len(orphan), "objects": objects,
                             "crops": sum(crops.values())}
        for i, c in enumerate(CLASSES):
            rows.append({"split": split, "class": c, "instances": counts[i], "crops": crops[c]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "class_distribution.csv", index=False)
    SUMMARY["splits"] = split_info
    print(split_info)

    piv = df.pivot(index="class", columns="split", values="instances").loc[CLASSES]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(CLASSES))
    w = 0.27
    for k, (split, col) in enumerate([("train", BLUE), ("val", ORANGE), ("test", GREY)]):
        ax.bar(x + (k - 1) * w, piv[split], w, label=split, color=col)
    ax.set_xticks(x, CLASSES, rotation=35, ha="right")
    ax.set_ylabel("Annotated instances")
    ax.set_title("Construction-PPE: annotated instances per class and split")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------- duplicate audit
def dhash(path, size=8):
    img = Image.open(path).convert("L")
    # Trim uniform (letterbox) borders so padding does not dominate the hash.
    g = np.asarray(img)
    mask = np.abs(g.astype(np.int16) - int(g[0, 0])) > 12
    if mask.any():
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    img = img.resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def duplicate_audit(threshold=4):
    import hashlib
    hashes, md5 = {}, {}
    for split in ["train", "val", "test"]:
        for p in images(split):
            hashes[(split, p.name)] = dhash(p)
            md5[(split, p.name)] = hashlib.md5(p.read_bytes()).hexdigest()
    train = [(k, h) for k, h in hashes.items() if k[0] == "train"]
    train_md5 = {v for k, v in md5.items() if k[0] == "train"}
    result, pairs = {}, []
    for split in ["val", "test"]:
        near, exact = [], 0
        for k, h in hashes.items():
            if k[0] != split:
                continue
            if md5[k] in train_md5:
                exact += 1
            best = min(train, key=lambda t: bin(t[1] ^ h).count("1"))
            dist = bin(best[1] ^ h).count("1")
            if dist <= threshold:
                near.append(k[1])
                pairs.append((split, k[1], best[0][1], dist))
        result[split] = {"exact_duplicates": exact, "near_duplicates": len(near),
                         "near_duplicate_files": near}
    SUMMARY["duplicate_audit"] = {s: {k: v for k, v in r.items() if k != "near_duplicate_files"}
                                  for s, r in result.items()}
    SUMMARY["duplicate_audit"]["threshold_bits"] = threshold
    print(SUMMARY["duplicate_audit"])

    # figure: 3 example pairs (test vs train)
    tp = sorted([p for p in pairs if p[0] == "test"], key=lambda t: t[3])
    ex = [tp[i] for i in sorted({0, len(tp) // 2, len(tp) - 1})] if tp else []
    if ex:
        fig, axes = plt.subplots(len(ex), 2, figsize=(8, 2.8 * len(ex)))
        axes = np.atleast_2d(axes)
        for r, (_, test_name, train_name, d) in enumerate(ex):
            for c, (split, name) in enumerate([("test", test_name), ("train", train_name)]):
                im = cv2.cvtColor(cv2.imread(str(DATA / "images" / split / name)), cv2.COLOR_BGR2RGB)
                axes[r, c].imshow(im)
                axes[r, c].set_title(f"{split}: {name}" + (f"  (dHash distance {d})" if c == 0 else ""),
                                     fontsize=9)
                axes[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(FIG / "near_duplicates.png", dpi=170)
        plt.close(fig)

    clean = [p for p in images("test") if p.name not in set(result["test"]["near_duplicate_files"])]
    (OUT / "test_clean.txt").write_text("\n".join(str(p) for p in clean), encoding="utf-8")
    return set(result["test"]["near_duplicate_files"])


# --------------------------------------------------------------- YOLO evaluation
def yolo_eval():
    model = YOLO(str(YOLO_PATH))
    n_params = sum(p.numel() for p in model.model.parameters())
    SUMMARY["yolo_params"] = n_params

    def run(split_or_yaml, name, split="test"):
        m = model.val(data=split_or_yaml, split=split, imgsz=640, batch=8, device=0,
                      workers=0, plots=True, project=str(PROJECT / "runs" / "detect"),
                      name=name, exist_ok=True, verbose=False)
        return m

    m = run(str(DATA / "construction-ppe.yaml"), "report_eval_test")
    rows = []
    nt_img = getattr(m, "nt_per_image", None)
    nt_cls = getattr(m, "nt_per_class", None)
    for i, c in enumerate(CLASSES):
        p, r, ap50, ap = m.box.class_result(list(m.box.ap_class_index).index(i)) \
            if i in list(m.box.ap_class_index) else (0, 0, 0, 0)
        rows.append({"class": c,
                     "images": int(nt_img[i]) if nt_img is not None else None,
                     "instances": int(nt_cls[i]) if nt_cls is not None else None,
                     "precision": p, "recall": r, "mAP50": ap50, "mAP50_95": ap})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "yolo_test_per_class.csv", index=False)
    SUMMARY["yolo_test"] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                            "speed_ms": m.speed}
    cm = m.confusion_matrix.matrix  # rows = predicted, cols = true (incl. background)
    np.save(OUT / "yolo_confusion.npy", cm)
    col = cm.sum(0)
    norm = cm / np.where(col == 0, 1, col)
    SUMMARY["yolo_cm_diag_norm"] = {c: round(float(norm[i, i]), 3) for i, c in enumerate(CLASSES)}
    SUMMARY["yolo_cm_missed_norm"] = {c: round(float(norm[-1, i]), 3) for i, c in enumerate(CLASSES)}
    print(df.round(3))
    print(SUMMARY["yolo_test"])

    # clean subset
    yaml_clean = OUT / "clean.yaml"
    yaml_clean.write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: {(OUT / 'test_clean.txt').as_posix()}\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    mc = run(str(yaml_clean), "report_eval_test_clean")
    (DATA / "labels" / "test.cache").unlink(missing_ok=True)  # subset cache must not persist
    SUMMARY["yolo_test_clean"] = {"precision": float(mc.box.mp), "recall": float(mc.box.mr),
                                  "mAP50": float(mc.box.map50), "mAP50_95": float(mc.box.map)}
    print("clean", SUMMARY["yolo_test_clean"])

    # bar chart
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, df["mAP50"], 0.4, label="mAP@0.5", color=BLUE)
    ax.bar(x + 0.2, df["mAP50_95"], 0.4, label="mAP@0.5:0.95", color=ORANGE)
    ax.set_xticks(x, CLASSES, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("YOLO11n per-class test mAP")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "yolo_per_class_map.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------- YOLO training curves
def yolo_training():
    df = pd.read_csv(PROJECT / "runs" / "detect" / "ppe_yolo" / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    # Ultralytics fitness = 0.1*mAP50 + 0.9*mAP50-95 (older) or mAP50-95 (newer)
    SUMMARY["yolo_training"] = {
        "epochs": int(df["epoch"].max()),
        "train_time_s": float(df["time"].iloc[-1]),
        "best_epoch": int(best["epoch"]),
        "best_val_map50": float(best["metrics/mAP50(B)"]),
        "best_val_map50_95": float(best["metrics/mAP50-95(B)"]),
        "first_val_map50": float(df["metrics/mAP50(B)"].iloc[0]),
        "first_val_map50_95": float(df["metrics/mAP50-95(B)"].iloc[0]),
        "last5_change_map50_95": float(df["metrics/mAP50-95(B)"].iloc[-1] - df["metrics/mAP50-95(B)"].iloc[-6]),
        "loss_first": {k: float(df[k].iloc[0]) for k in ["train/box_loss", "train/cls_loss", "train/dfl_loss"]},
        "loss_last": {k: float(df[k].iloc[-1]) for k in ["train/box_loss", "train/cls_loss", "train/dfl_loss"]},
        "max_lr": float(df["lr/pg0"].max()),
    }
    print(SUMMARY["yolo_training"])


# --------------------------------------------------------------- ResNet
def load_resnet():
    ck = torch.load(RESNET_PATH, map_location=DEVICE, weights_only=True)
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(ck["class_names"]))
    m.load_state_dict(ck["model_state_dict"])
    return m.to(DEVICE).eval(), ck["class_names"]


TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def resnet_eval(dup_test):
    model, names = load_resnet()
    SUMMARY["resnet_params"] = sum(p.numel() for p in model.parameters())
    ds = datasets.ImageFolder(DATA / "resnet_crops" / "test", transform=TF)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    preds, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            preds += model(x.to(DEVICE)).argmax(1).cpu().tolist()
            labels += y.tolist()
    rep = classification_report(labels, preds, target_names=names, output_dict=True, zero_division=0)
    SUMMARY["resnet_test"] = {
        "n": len(labels), "accuracy": rep["accuracy"],
        "macro": rep["macro avg"], "weighted": rep["weighted avg"]}
    pd.DataFrame({c: rep[c] for c in names}).T.loc[[c for c in CLASSES]].to_csv(OUT / "resnet_test_per_class.csv")
    cm = confusion_matrix(labels, preds)
    pd.DataFrame(cm, index=names, columns=names).to_csv(OUT / "resnet_confusion.csv")
    off = [(names[i], names[j], int(cm[i, j])) for i in range(len(names)) for j in range(len(names)) if i != j]
    SUMMARY["resnet_top_confusions"] = sorted(off, key=lambda t: -t[2])[:8]
    SUMMARY["resnet_diag"] = {names[i]: [int(cm[i, i]), int(cm[i].sum())] for i in range(len(names))}

    # clean subset: crops named <imagestem>_<idx>.jpg
    dup_stems = {Path(n).stem for n in dup_test}
    keep = [k for k, (path, _) in enumerate(ds.samples) if Path(path).stem.rsplit("_", 1)[0] not in dup_stems]
    lc = [labels[k] for k in keep]
    pc = [preds[k] for k in keep]
    SUMMARY["resnet_test_clean"] = {"n": len(keep), "accuracy": accuracy_score(lc, pc),
                                    "macro_f1": f1_score(lc, pc, average="macro", zero_division=0)}
    print(SUMMARY["resnet_test"], SUMMARY["resnet_test_clean"])

    # training-history figure
    h = pd.read_csv(PROJECT / "results" / "metrics" / "resnet18_history.csv")
    best = h.loc[h["val_macro_f1"].idxmax()]
    SUMMARY["resnet_training"] = {"epochs_run": int(h["epoch"].max()), "best_epoch": int(best["epoch"]),
                                  "best_val_f1": float(best["val_macro_f1"]),
                                  "best_val_acc": float(best["val_accuracy"]),
                                  "history": h.round(4).to_dict(orient="records")}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].plot(h.epoch, h.train_loss, "-o", ms=3, color=BLUE, label="train")
    axes[0].plot(h.epoch, h.val_loss, "-o", ms=3, color=ORANGE, label="validation")
    axes[0].set_title("Weighted cross-entropy loss")
    axes[1].plot(h.epoch, h.train_accuracy, "-o", ms=3, color=BLUE, label="train")
    axes[1].plot(h.epoch, h.val_accuracy, "-o", ms=3, color=ORANGE, label="validation")
    axes[1].set_title("Accuracy")
    axes[2].plot(h.epoch, h.train_macro_f1, "-o", ms=3, color=BLUE, label="train")
    axes[2].plot(h.epoch, h.val_macro_f1, "-o", ms=3, color=ORANGE, label="validation")
    axes[2].axvline(best["epoch"], color=GREY, ls="--", lw=1)
    axes[2].text(best["epoch"] + 0.3, 0.7, f"best epoch {int(best['epoch'])}", color=GREY, fontsize=8)
    axes[2].set_title("Macro F1-score")
    for a in axes:
        a.set_xlabel("Epoch")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "resnet_training_curves.png", dpi=200)
    plt.close(fig)
    return model, names


# --------------------------------------------------------------- same-object comparison
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def same_object(resnet, rnames):
    yolo = YOLO(str(YOLO_PATH))
    rec = []
    for p in images("test"):
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        gts = []
        for c, xc, yc, w, h in read_labels(DATA / "labels" / "test" / f"{p.stem}.txt"):
            gts.append((c, [(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H]))
        r = yolo.predict(img, conf=0.25, imgsz=640, device=0, verbose=False)[0]
        dets = [(int(b.cls), b.xyxy[0].tolist()) for b in r.boxes]
        cand = sorted(((iou(g[1], d[1]), gi, di) for gi, g in enumerate(gts) for di, d in enumerate(dets)),
                      reverse=True)
        used_g, used_d, match = set(), set(), {}
        for v, gi, di in cand:
            if v < 0.5:
                break
            if gi in used_g or di in used_d:
                continue
            used_g.add(gi); used_d.add(di); match[gi] = di
        for gi, (c, box) in enumerate(gts):
            row = {"image": p.name, "true": CLASSES[c], "found": gi in match,
                   "yolo_pred": None, "resnet_pred": None}
            if gi in match:
                dc, db = dets[match[gi]]
                row["yolo_pred"] = CLASSES[dc]
                x1, y1, x2, y2 = [int(v) for v in db]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                crop = img[y1:y2, x1:x2]
                if crop.size:
                    t = TF(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEVICE)
                    with torch.inference_mode():
                        row["resnet_pred"] = rnames[int(resnet(t).argmax(1))]
            rec.append(row)
    df = pd.DataFrame(rec)
    df.to_csv(OUT / "same_object.csv", index=False)
    df["yolo_ok"] = df.found & (df.yolo_pred == df.true)
    df["resnet_ok"] = df.found & (df.resnet_pred == df.true)

    def macro(col_pred):
        y_true = df.true
        y_pred = df[col_pred].where(df.found, "__missed__").fillna("__missed__")
        return f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)

    b = int((df.yolo_ok & ~df.resnet_ok).sum())
    c = int((~df.yolo_ok & df.resnet_ok).sum())
    n = b + c
    pval = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    found = df[df.found]
    SUMMARY["same_object"] = {
        "objects": len(df), "found_rate": float(df.found.mean()),
        "yolo_acc": float(df.yolo_ok.mean()), "resnet_on_yolo_acc": float(df.resnet_ok.mean()),
        "yolo_macro_f1": macro("yolo_pred"), "resnet_macro_f1": macro("resnet_pred"),
        "yolo_label_acc_when_found": float((found.yolo_pred == found.true).mean()),
        "resnet_label_acc_when_found": float((found.resnet_pred == found.true).mean()),
        "only_yolo_correct": b, "only_resnet_correct": c, "mcnemar_p": pval,
    }
    per = df.groupby("true").agg(objects=("found", "size"), found=("found", "mean"),
                                 yolo_acc=("yolo_ok", "mean"), resnet_acc=("resnet_ok", "mean")).loc[CLASSES]
    per.to_csv(OUT / "same_object_per_class.csv")
    SUMMARY["same_object_per_class"] = per.round(3).reset_index().to_dict(orient="records")
    print(SUMMARY["same_object"])
    print(per.round(3))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.27, per.found, 0.27, label="found by YOLO (IoU ≥ 0.5)", color=GREY)
    ax.bar(x, per.yolo_acc, 0.27, label="YOLO11n correct", color=BLUE)
    ax.bar(x + 0.27, per.resnet_acc, 0.27, label="YOLO box + ResNet-18 correct", color=ORANGE)
    ax.set_xticks(x, CLASSES, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of test objects")
    ax.set_title("Same-object evaluation on the test split (one-to-one matching, conf 0.25)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "same_object_per_class.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------- hybrid batch + timing
def hybrid_and_timing():
    h = pd.read_csv(PROJECT / "results" / "predictions" / "hybrid_batch_report.csv")
    SUMMARY["hybrid_batch"] = {
        "images": int(h.image.nunique()), "detections": len(h),
        "agreement": float(h.models_agree.mean()),
        "mean_yolo_conf": float(h.yolo_confidence.mean()),
        "mean_resnet_conf": float(h.resnet_confidence.mean()),
        "per_class": h.groupby("yolo_class").agg(n=("models_agree", "size"),
                                                 agree=("models_agree", "mean")).round(3)
        .reset_index().to_dict(orient="records"),
        "top_disagreements": h[~h.models_agree].groupby(["yolo_class", "resnet_class"]).size()
        .sort_values(ascending=False).head(6).reset_index().values.tolist(),
    }
    t = pd.read_csv(PROJECT / "results" / "metrics" / "inference_time_comparison.csv")
    SUMMARY["timing"] = t.to_dict(orient="records")
    print(SUMMARY["hybrid_batch"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    agg = SUMMARY["hybrid_batch"]["per_class"]
    agg = sorted(agg, key=lambda r: CLASSES.index(r["yolo_class"]))
    axes[0].bar([r["yolo_class"] for r in agg], [r["agree"] for r in agg], color=BLUE)
    for i, r in enumerate(agg):
        axes[0].text(i, r["agree"] + 0.02, str(r["n"]), ha="center", fontsize=7, color=GREY)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Hybrid agreement by YOLO class (n above bars)")
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].set_ylabel("Share where ResNet agrees")
    lab = ["YOLO11n\n(full image)", "ResNet-18\n(one crop)"]
    axes[1].bar(np.arange(2) - 0.2, t["Median Time (ms)"], 0.4, color=BLUE, label="median")
    axes[1].bar(np.arange(2) + 0.2, t["P95 Time (ms)"], 0.4, color=ORANGE, label="95th percentile")
    axes[1].set_xticks(range(2), lab)
    axes[1].set_ylabel("Latency (ms, batch 1)")
    axes[1].set_title("Inference latency on RTX 3050 Laptop GPU")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "hybrid_and_latency.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    environment()
    dataset_stats()
    dups = duplicate_audit()
    yolo_training()
    yolo_eval()
    resnet, rnames = resnet_eval(dups)
    same_object(resnet, rnames)
    hybrid_and_timing()
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=2, default=str), encoding="utf-8")
    print("\nSaved", OUT / "summary.json")
