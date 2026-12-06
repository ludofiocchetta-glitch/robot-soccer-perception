import argparse
import inspect
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from classification_model import MyCNN
from regression_model import MyCNNRegressor
from regression_dataset import compute_iou, decode_boxes, one_hot_classes
from dataset_part2 import CLASS_NAMES, BACKGROUND_CLASS_ID, parse_labelstudio_t2, build_t2_datasets
from train_part2 import load_regressor
from prediction_part2 import detect_on_image, save_visual_inspection


VERIFIED_TASK_IDS = [
    3451, 3452, 3453, 3455, 3456,
    3457, 3458, 3463, 3468, 3470,
    3474, 3475, 3476, 3477, 3478
]

# Detect whether decode_boxes uses center-based (cx, cy) or top-left (x, y) parameterization
_PROBE_DEC = decode_boxes(
    np.array([[0.0, 0.0, np.log(0.5), 0.0]], dtype=np.float32),
    np.array([[0.0, 0.0, 100.0, 100.0]], dtype=np.float32),
)
USE_CENTER_PARAM = bool(_PROBE_DEC[0, 0] > 1.0)


def load_verified_records(json_path: str, batch_dir: str, verified_ids: list[int]) -> list[dict]:
    """Parse LabelStudio export and keep only the manually verified task IDs"""
    sig = inspect.signature(parse_labelstudio_t2)
    params = list(sig.parameters.keys())
    if "exported_json_path" in params and "batch_dir" in params:
        records = parse_labelstudio_t2(batch_dir=batch_dir, exported_json_path=json_path)
    else:
        records = parse_labelstudio_t2(json_path, batch_dir)

    verified_set = set(verified_ids)
    filtered = [r for r in records if int(r["task_id"]) in verified_set]
    filtered.sort(key=lambda r: int(r["task_id"]))
    if not filtered:
        raise RuntimeError("no verified task found in the exported JSON")
    return filtered


def extract_split_data(split_obj):
    """safely unpack records, classification data, and regression data from build_t2_datasets output"""
    if isinstance(split_obj, dict):
        records = split_obj.get("records") or split_obj.get("images")
        cls_data = split_obj.get("cls") or split_obj.get("classification")
        reg_data = split_obj.get("reg") or split_obj.get("regression")
        if cls_data is None and "x_cls" in split_obj:
            cls_data = (split_obj["x_cls"], split_obj["y_cls"])
        if reg_data is None and "x_reg" in split_obj:
            reg_data = (
                split_obj["x_reg"],
                split_obj["cls_reg"],
                split_obj["y_reg"],
                split_obj["crop_boxes"],
                split_obj["gt_boxes"],
            )
        return records, cls_data, reg_data
    elif isinstance(split_obj, (tuple, list)) and len(split_obj) == 3:
        return split_obj[0], split_obj[1], split_obj[2]
    raise ValueError(f"structure not recognize: {type(split_obj)}")


def extract_gt_boxes_labels(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Safely extract (N, 4) boxes and (N,) class_ids from a parsed LabelStudio record"""
    if "boxes" in rec and "labels" in rec:
        boxes = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["labels"], dtype=np.int64).reshape(-1)
        return boxes, labels
    if "gt_boxes" in rec and "gt_labels" in rec:
        boxes = np.asarray(rec["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["gt_labels"], dtype=np.int64).reshape(-1)
        return boxes, labels

    if isinstance(CLASS_NAMES, dict):
        name_to_id = {str(v).strip().lower(): int(k) for k, v in CLASS_NAMES.items()}
    else:
        offset = 0 if len(CLASS_NAMES) == 8 else 1
        name_to_id = {str(v).strip().lower(): i + offset for i, v in enumerate(CLASS_NAMES)}

    for key in ("annotations", "objects", "targets"):
        if key in rec:
            anns = rec[key]
            if not anns:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            boxes, labels = [], []
            for a in anns:
                b = a.get("bbox") if "bbox" in a else a.get("box")
                c = (
                    a.get("class_id")
                    if "class_id" in a
                    else a.get("label", a.get("class_name", a.get("name")))
                )
                if b is None or c is None:
                    continue
                if isinstance(c, str) and not c.strip().isdigit():
                    cid = name_to_id[c.strip().lower()]
                else:
                    cid = int(c)
                boxes.append(b)
                labels.append(cid)
            if not boxes:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64)

    raise KeyError(f"ground-truth keys not found in the record. keys accessible: {list(rec.keys())}")


def get_record_image(rec: dict):
    """Safely retrieve image from a parsed LabelStudio record"""
    if "image" in rec and rec["image"] is not None:
        return rec["image"]
    if "image_path" in rec:
        return Image.open(rec["image_path"]).convert("RGB")
    raise KeyError(f"image not found in the record. keys accessible: {list(rec.keys())}")


def ensure_onehot(cls_arr: np.ndarray) -> np.ndarray:
    """Convert 1-indexed class IDs (1..7) to 2D one-hot matrix (N, 7)"""
    arr = np.asarray(cls_arr)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 1:
        if len(arr) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        idx = (arr.astype(np.int64) - 1) if arr.min() >= 1 else arr.astype(np.int64)
        try:
            return np.asarray(one_hot_classes(idx), dtype=np.float32)
        except TypeError:
            return np.asarray(one_hot_classes(idx, 7), dtype=np.float32)
    return arr.astype(np.float32)


def augment_horizontal_flip_cls(x_patches: np.ndarray, y_labels: np.ndarray):
    """double classification patches via horizontal flip, swapping L/T/X symmetrically (labels stay invariant)"""
    x_flip = x_patches[:, :, ::-1, :].copy()
    return np.concatenate([x_patches, x_flip], axis=0), np.concatenate([y_labels, y_labels], axis=0)


def augment_horizontal_flip_reg(
    x_patches: np.ndarray,
    x_cls: np.ndarray,
    y_offsets: np.ndarray,
    crop_boxes: np.ndarray,
    gt_boxes: np.ndarray
):
    """double regression patches via horizontal flip with geometrically consistent boxes and offsets"""
    x_flip = x_patches[:, :, ::-1, :].copy()

    # Mirror crop and gt boxes horizontally around x = 0: x_new = -(x + w)
    crop_flip = crop_boxes.copy()
    gt_flip = gt_boxes.copy()
    crop_flip[:, 0] = -(crop_boxes[:, 0] + crop_boxes[:, 2])
    gt_flip[:, 0] = -(gt_boxes[:, 0] + gt_boxes[:, 2])

    y_flip = y_offsets.copy()
    if USE_CENTER_PARAM:
        y_flip[:, 0] = -y_flip[:, 0]
    else:
        y_flip[:, 0] = (gt_flip[:, 0] - crop_flip[:, 0]) / np.maximum(crop_flip[:, 2], 1e-6)

    return (
        np.concatenate([x_patches, x_flip], axis=0),
        np.concatenate([x_cls, x_cls], axis=0),
        np.concatenate([y_offsets, y_flip], axis=0),
        np.concatenate([crop_boxes, crop_flip], axis=0),
        np.concatenate([gt_boxes, gt_flip], axis=0)
    )


def finetune_classifier(
    cnn_cls: MyCNN,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 12,
    lr: float = 1e-4,
    batch_size: int = 64
) -> tuple[MyCNN, list[float]]:
    """in-place fine-tuning of MyCNN preserving HSLVision pre-trained weights and normalization"""
    x_aug, y_aug = augment_horizontal_flip_cls(x_train, y_train)
    x_tensor = cnn_cls._preprocess(x_aug, fit=False)

    class_to_idx = {int(c): i for i, c in enumerate(cnn_cls.classes)}
    y_idx = torch.tensor([class_to_idx[int(c)] for c in y_aug], dtype=torch.long)

    # class weighting to handle background vs rare T2 classes
    counts = np.bincount(y_idx.numpy(), minlength=len(cnn_cls.classes)).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (len(cnn_cls.classes) * np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 0.5, 4.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=cnn_cls.device))

    optimizer = torch.optim.Adam(cnn_cls.net.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tensor, y_idx), batch_size=batch_size, shuffle=True)

    loss_history = []
    cnn_cls.net.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(cnn_cls.device), by.to(cnn_cls.device)
            optimizer.zero_grad()
            logits = cnn_cls.net(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        epoch_loss = total_loss / len(x_tensor)
        loss_history.append(epoch_loss)
        if epoch % 4 == 0 or epoch == epochs:
            print(f"  [CLS Fine-Tune] Epoch {epoch:02d}/{epochs} - Loss: {epoch_loss:.4f}")

    cnn_cls.net.eval()
    return cnn_cls, loss_history


def finetune_regressor(
    cnn_reg: MyCNNRegressor,
    x_patches: np.ndarray,
    x_cls: np.ndarray,
    y_offsets: np.ndarray,
    crop_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    epochs: int = 15,
    lr: float = 2e-4,
    batch_size: int = 64
) -> tuple[MyCNNRegressor, list[float]]:
    """in-place fine-tuning of MyCNNRegressor preserving HSLVision pre-trained weights"""
    x_cls_oh = ensure_onehot(x_cls)
    x_p, x_c, y_o, c_b, g_b = augment_horizontal_flip_reg(
        x_patches, x_cls_oh, y_offsets, crop_boxes, gt_boxes
    )

    if hasattr(cnn_reg, "_preprocess"):
        x_tensor = cnn_reg._preprocess(x_p, fit=False)
    else:
        arr = np.transpose(x_p, (0, 3, 1, 2)).astype(np.float32)
        if hasattr(cnn_reg, "mean") and cnn_reg.mean is not None:
            arr = (arr - cnn_reg.mean) / (cnn_reg.std + 1e-8)
        x_tensor = torch.tensor(arr, dtype=torch.float32)

    cls_tensor = torch.tensor(x_c, dtype=torch.float32)
    y_tensor = torch.tensor(y_o, dtype=torch.float32)
    crop_tensor = torch.tensor(c_b, dtype=torch.float32)
    gt_tensor = torch.tensor(g_b, dtype=torch.float32)

    smooth_l1 = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(cnn_reg.net.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(x_tensor, cls_tensor, y_tensor, crop_tensor, gt_tensor),
        batch_size=batch_size,
        shuffle=True
    )

    loss_history = []
    cnn_reg.net.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for bx, bc, by, bcrop, bgt in loader:
            bx, bc, by = bx.to(cnn_reg.device), bc.to(cnn_reg.device), by.to(cnn_reg.device)
            bcrop, bgt = bcrop.to(cnn_reg.device), bgt.to(cnn_reg.device)

            optimizer.zero_grad()
            pred = cnn_reg.net(bx, bc)
            l1 = smooth_l1(pred, by)

            # differentiable IoU loss matching decode_boxes parameterization
            pw = bcrop[:, 2] * torch.exp(torch.clamp(pred[:, 2], -4.0, 4.0))
            ph = bcrop[:, 3] * torch.exp(torch.clamp(pred[:, 3], -4.0, 4.0))
            if USE_CENTER_PARAM:
                pcx = (bcrop[:, 0] + 0.5 * bcrop[:, 2]) + pred[:, 0] * bcrop[:, 2]
                pcy = (bcrop[:, 1] + 0.5 * bcrop[:, 3]) + pred[:, 1] * bcrop[:, 3]
                px = pcx - 0.5 * pw
                py = pcy - 0.5 * ph
            else:
                px = bcrop[:, 0] + pred[:, 0] * bcrop[:, 2]
                py = bcrop[:, 1] + pred[:, 1] * bcrop[:, 3]

            ix1 = torch.maximum(px, bgt[:, 0])
            iy1 = torch.maximum(py, bgt[:, 1])
            ix2 = torch.minimum(px + pw, bgt[:, 0] + bgt[:, 2])
            iy2 = torch.minimum(py + ph, bgt[:, 1] + bgt[:, 3])
            inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)
            union = pw * ph + bgt[:, 2] * bgt[:, 3] - inter + 1e-6
            iou_loss = 1.0 - (inter / union).mean()

            loss = l1 + 0.5 * iou_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)

        epoch_loss = total_loss / len(x_tensor)
        loss_history.append(epoch_loss)
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  [REG Fine-Tune] Epoch {epoch:02d}/{epochs} - Loss: {epoch_loss:.4f}")

    cnn_reg.net.eval()
    return cnn_reg, loss_history


def save_regressor_weights(cnn_reg: MyCNNRegressor, path: str | Path) -> None:
    """save MyCNNRegressor state compatible with load_regressor"""
    try:
        from train_part2 import save_regressor
        save_regressor(cnn_reg, path)
    except ImportError:
        payload = {
            "state_dict": cnn_reg.net.state_dict(),
            "mean": getattr(cnn_reg, "mean", None),
            "std": getattr(cnn_reg, "std", None),
            "lr": getattr(cnn_reg, "lr", 2e-4),
        }
        torch.save(payload, path)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """11-point / area-under-curve Precision-Recall AP."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_models(
    cnn_cls: MyCNN,
    cnn_reg: MyCNNRegressor,
    test_records: list[dict],
    cls_test: tuple,
    reg_test: tuple,
    conf_thresh: float = 0.95,
    iou_thresh: float = 0.50
) -> tuple[dict, dict[int, list[dict]]]:
    """evaluate patch-level classification/regression and full-image detection metrics"""
    # patch-level classification
    x_cls_test, y_cls_test = cls_test
    x_tensor = cnn_cls._preprocess(x_cls_test, fit=False)
    cnn_cls.net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_tensor), 256):
            logits = cnn_cls.net(x_tensor[i : i + 256].to(cnn_cls.device))
            idx = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(cnn_cls.classes[idx])
    y_pred = np.concatenate(preds, axis=0)
    patch_acc = float(np.mean(y_pred == y_cls_test))

    f1_list = []
    for c in np.unique(y_cls_test):
        tp = np.sum((y_pred == c) & (y_cls_test == c))
        fp = np.sum((y_pred == c) & (y_cls_test != c))
        fn = np.sum((y_pred != c) & (y_cls_test == c))
        denom = 2 * tp + fp + fn
        f1_list.append(float(2 * tp / denom) if denom > 0 else 0.0)
    patch_macro_f1 = float(np.mean(f1_list))

    # patch-level regression mIoU
    x_reg_p, x_reg_c, _, crop_test, gt_test = reg_test
    x_reg_c_oh = ensure_onehot(x_reg_c)
    pred_offsets = cnn_reg.predict(x_reg_p, x_reg_c_oh)
    decoded_test = decode_boxes(pred_offsets, crop_test)
    patch_reg_miou = float(np.mean(compute_iou(decoded_test, gt_test)))

    # full-image object detection evaluation (mAP@0.5, Precision, Recall, matched mIoU)
    all_dets_by_cls = {cid: [] for cid in range(1, 8)}
    gt_count_by_cls = {cid: 0 for cid in range(1, 8)}
    matched_ious = []
    total_tp, total_fp, total_gt = 0, 0, 0
    dets_by_task: dict[int, list[dict]] = {}

    for rec in test_records:
        tid = int(rec["task_id"])
        img = get_record_image(rec)
        gt_boxes, gt_labels = extract_gt_boxes_labels(rec)

        dets = detect_on_image(img, cnn_cls, cnn_reg, conf_thresh=conf_thresh, nms_iou=0.25)
        dets_by_task[tid] = dets

        for cid in range(1, 8):
            c_gt = gt_boxes[gt_labels == cid]
            gt_count_by_cls[cid] += len(c_gt)
            total_gt += len(c_gt)

            c_dets = sorted([d for d in dets if d["class_id"] == cid], key=lambda x: -x["score"])
            matched = np.zeros(len(c_gt), dtype=bool)

            for d in c_dets:
                d_box = np.asarray(d["bbox"], dtype=np.float32)[None, :]
                if len(c_gt) == 0:
                    all_dets_by_cls[cid].append((d["score"], 0))
                    total_fp += 1
                    continue

                ious = compute_iou(np.repeat(d_box, len(c_gt), axis=0), c_gt)
                best_idx = int(np.argmax(ious))
                best_iou = float(ious[best_idx])

                if best_iou >= iou_thresh and not matched[best_idx]:
                    matched[best_idx] = True
                    all_dets_by_cls[cid].append((d["score"], 1))
                    matched_ious.append(best_iou)
                    total_tp += 1
                else:
                    all_dets_by_cls[cid].append((d["score"], 0))
                    total_fp += 1

    aps = []
    for cid in range(1, 8):
        n_gt = gt_count_by_cls[cid]
        if n_gt == 0:
            continue
        records_c = sorted(all_dets_by_cls[cid], key=lambda x: -x[0])
        if not records_c:
            aps.append(0.0)
            continue
        tps = np.cumsum([r[1] for r in records_c])
        fps = np.cumsum([1 - r[1] for r in records_c])
        recalls = tps / n_gt
        precisions = tps / np.maximum(tps + fps, 1e-8)
        aps.append(compute_ap(recalls, precisions))

    det_precision = total_tp / max(total_tp + total_fp, 1)
    det_recall = total_tp / max(total_gt, 1)
    det_f1 = (2 * det_precision * det_recall / max(det_precision + det_recall, 1e-8))
    det_miou = float(np.mean(matched_ious)) if matched_ious else 0.0
    map_50 = float(np.mean(aps)) if aps else 0.0

    metrics = {
        "accuracy": patch_acc,
        "macro_f1": patch_macro_f1,
        "reg_miou": patch_reg_miou,
        "precision": det_precision,
        "recall": det_recall,
        "f1": det_f1,
        "miou": det_miou,
        "mAP_50": map_50
    }
    return metrics, dets_by_task


def draw_boxes_pil(img, detections: list[dict], color: str = "lime") -> Image.Image:
    if isinstance(img, (str, Path)):
        vis = Image.open(img).convert("RGB")
    elif isinstance(img, np.ndarray):
        vis = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    else:
        vis = img.copy()
    draw = ImageDraw.Draw(vis)
    for det in detections:
        x, y, w, h = det["bbox"]
        label = f"{det['class_name']} ({det['score']:.2f})"
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        draw.text((x + 2, max(0, y - 14)), label, fill="yellow")
    return vis


def plot_training_losses(cls_losses: list[float], reg_losses: list[float], out_path: Path) -> None:
    """plot training loss curves for classifier and regressor fine-tuning"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(range(1, len(cls_losses) + 1), cls_losses, marker="o", color="#182fa0", linewidth=2)
    axes[0].set_title("MyCNN Fine-Tuning Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(range(1, len(reg_losses) + 1), reg_losses, marker="s", color="#ff7f0e", linewidth=2)
    axes[1].set_title("MyCNNRegressor Fine-Tuning Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Smooth L1 + 0.5 * IoU Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_metrics_comparison(zs_metrics: dict, ft_metrics: dict, out_path: Path) -> None:
    """plot bar chart comparing Zero-Shot vs Fine-Tuned detection metrics"""
    keys = ["precision", "recall", "f1", "miou", "mAP_50"]
    labels = ["Precision", "Recall", "F1-Score", "mIoU (TP)", "mAP@0.5"]
    zs_vals = [zs_metrics[k] for k in keys]
    ft_vals = [ft_metrics[k] for k in keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    rects1 = ax.bar(x - width / 2, zs_vals, width, label="Zero-Shot (HSLVision -> T2)", color="#5891a4")
    rects2 = ax.bar(x + width / 2, ft_vals, width, label="Fine-Tuned (T2)", color="#1c42a1")

    ax.set_ylabel("Score")
    ax.set_title("Zero-Shot vs Fine-Tuned")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_before_after_grid(
    test_records: list[dict],
    zs_dets: dict[int, list[dict]],
    ft_dets: dict[int, list[dict]],
    out_path: Path
) -> None:
    """plot side-by-side Zero-Shot vs Fine-Tuned predictions on the unseen test images"""
    n = len(test_records)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, rec in enumerate(test_records):
        tid = int(rec["task_id"])
        img = get_record_image(rec)

        vis_before = draw_boxes_pil(img, zs_dets.get(tid, []), color="red")
        vis_after = draw_boxes_pil(img, ft_dets.get(tid, []), color="lime")

        axes[row, 0].imshow(vis_before)
        axes[row, 0].set_title(f"Task {tid} - Zero-Shot ({len(zs_dets.get(tid, []))} det)")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(vis_after)
        axes[row, 1].set_title(f"Task {tid} - Fine-Tuned ({len(ft_dets.get(tid, []))} det)")
        axes[row, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="evaluate Zero-Shot & Fine-Tune on T2 verified subset")
    parser.add_argument("--json_path", type=str, default="t2_annotations.json")
    parser.add_argument("--batch_dir", type=str, default="t2_batch")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cls_epochs", type=int, default=12)
    parser.add_argument("--reg_epochs", type=int, default=15)
    parser.add_argument("--conf_thresh", type=float, default=0.95)
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    verified_records = load_verified_records(args.json_path, args.batch_dir, VERIFIED_TASK_IDS)
    print(f"Caricati {len(verified_records)} task verificati su T2: {[r['task_id'] for r in verified_records]}")

    splits = build_t2_datasets(verified_records, train_ratio=args.train_ratio, seed=args.seed)
    train_records, cls_train, reg_train = extract_split_data(splits["train"])
    test_records, cls_test, reg_test = extract_split_data(splits["test"])

    print(f"split for image -> Train: {len(train_records)} img ({[r['task_id'] for r in train_records]})")
    print(f"split for image -> Test:  {len(test_records)} img ({[r['task_id'] for r in test_records]})")

    # Zero-Shot evaluation
    cnn_cls = MyCNN.load("results/part2_cnn_cls.pth")
    cnn_reg = load_regressor("results/part2_cnn_reg.pth")

    print("\n--- evaluation ZERO-SHOT on Test Set T2 ---")
    zs_metrics, zs_test_dets = evaluate_models(
        cnn_cls, cnn_reg, test_records, cls_test, reg_test, conf_thresh=args.conf_thresh
    )
    for k, v in zs_metrics.items():
        print(f"  {k:16s}: {v:.4f}")

    # Fine-Tuning on T2 train split
    print("\n--- start FINE-TUNING on T2 train set ---")
    cnn_cls, cls_losses = finetune_classifier(cnn_cls, cls_train[0], cls_train[1], epochs=args.cls_epochs, lr=1e-4)
    cnn_reg, reg_losses = finetune_regressor(cnn_reg, *reg_train, epochs=args.reg_epochs, lr=2e-4)

    cnn_cls.save("results/part2_cnn_cls_ft.pth")
    save_regressor_weights(cnn_reg, "results/part2_cnn_reg_ft.pth")
    print("weights fine-tuned saved in 'results/part2_cnn_cls_ft.pth' and 'results/part2_cnn_reg_ft.pth'.")

    # Post Fine-Tuning Evaluation
    print("\n--- evaluation POST FINE-TUNING on Test Set T2 ---")
    ft_metrics, ft_test_dets = evaluate_models(
        cnn_cls, cnn_reg, test_records, cls_test, reg_test, conf_thresh=args.conf_thresh
    )
    for k, v in ft_metrics.items():
        print(f"  {k:16s}: {v:.4f}")

    # summary table
    print("\n=== compare ZERO-SHOT vs FINE-TUNED (T2 test set) ===")
    print(f"{'Metric':<18} | {'Zero-Shot':>10} | {'Fine-Tuned':>10} | {'Delta':>10}")
    print("-" * 56)
    for k in zs_metrics:
        z, f = zs_metrics[k], ft_metrics[k]
        print(f"{k:<18} | {z:10.4f} | {f:10.4f} | {f - z:+10.4f}")

    with open(results_dir / "t2_eval_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_ids": [int(r["task_id"]) for r in train_records],
                "test_ids": [int(r["task_id"]) for r in test_records],
                "zero_shot": zs_metrics,
                "fine_tuned": ft_metrics
            },
            f,
            indent=2
        )

    # generate and save plots
    plot_training_losses(cls_losses, reg_losses, results_dir / "t2_finetune_losses.png")
    plot_metrics_comparison(zs_metrics, ft_metrics, results_dir / "t2_metrics_comparison.png")
    plot_before_after_grid(test_records, zs_test_dets, ft_test_dets, results_dir / "t2_before_after_test.png")

    # save visual inspection images post fine-tuning for all 15 verified images
    vis_ft_dir = results_dir / "t2_visual_inspection_ft"
    vis_ft_dir.mkdir(parents=True, exist_ok=True)
    for rec in verified_records:
        tid = rec["task_id"]
        img = get_record_image(rec)
        dets = detect_on_image(img, cnn_cls, cnn_reg, conf_thresh=args.conf_thresh, nms_iou=0.25)
        save_visual_inspection(img, dets, vis_ft_dir / f"t2_vis_ft_{tid}.png")

    print(f"\nimages post fine-tuning saved in '{vis_ft_dir}/'.")
    print("plots saved in 'results/':")
    print("  - results/t2_finetune_losses.png")
    print("  - results/t2_metrics_comparison.png")
    print("  - results/t2_before_after_test.png")


if __name__ == "__main__":
    main()