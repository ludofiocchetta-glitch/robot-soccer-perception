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


def _get_class_name(cid: int) -> str:
    if isinstance(CLASS_NAMES, dict):
        return str(CLASS_NAMES.get(cid, CLASS_NAMES.get(cid - 1, f"Class_{cid}")))
    if isinstance(CLASS_NAMES, (list, tuple)):
        if 0 <= cid < len(CLASS_NAMES):
            return str(CLASS_NAMES[cid])
        if 1 <= cid <= len(CLASS_NAMES):
            return str(CLASS_NAMES[cid - 1])
    return f"Class_{cid}"


def _is_rotational_field_class(cid: int) -> bool:
    """True for isotropic ground classes (ball, penalty marks, L/T/X intersections), False for Robot/Goalpost"""
    if int(cid) == int(BACKGROUND_CLASS_ID):
        return False
    cname = _get_class_name(int(cid)).lower()
    return any(k in cname for k in ("ball", "penalty", "intersection"))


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
    if "bboxes" in rec and "class_ids" in rec:
        boxes = np.asarray(rec["bboxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["class_ids"], dtype=np.int64).reshape(-1)
        return boxes, labels
    if "boxes" in rec and "labels" in rec:
        boxes = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["labels"], dtype=np.int64).reshape(-1)
        return boxes, labels
    if "gt_boxes" in rec and "gt_labels" in rec:
        boxes = np.asarray(rec["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(rec["gt_labels"], dtype=np.int64).reshape(-1)
        return boxes, labels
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


def _to_rgb_array(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        arr = img.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        return arr
    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float32)
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _green_turf_ratio(rgb_patch: np.ndarray) -> float:
    if rgb_patch.size == 0:
        return 0.0
    green_dom = rgb_patch[:, :, 1] - np.maximum(rgb_patch[:, :, 0], rgb_patch[:, :, 2])
    return float(np.mean(green_dom > 12.0))


def _is_valid_field_detection(rgb: np.ndarray, bbox: list[float], cname: str) -> bool:
    """Ensure detections are anchored to the green turf pitch rather than white fences, stands, or ego-robot chassis"""
    img_h, img_w = rgb.shape[:2]
    x, y, w, h = bbox
    cy = y + 0.5 * h

    # 1. Exclude observer robot's own lower torso/shoulder at the bottom of the frame
    if ("robot" in cname or "goalpost" in cname) and cy > 0.68 * img_h:
        return False

    # 2. Penalty marks are compact spots (~8-24 px), never elongated line segments
    if "penalty" in cname and (w > 26.0 or h > 26.0):
        return False

    # 3. For vertical objects (Robot, Goalpost), their base/feet MUST stand on green turf
    if "robot" in cname or "goalpost" in cname:
        pad_x = max(6.0, 0.30 * w)
        x1 = max(0, int(round(x - pad_x)))
        x2 = min(img_w, int(round(x + w + pad_x)))
        y1 = max(0, int(round(y + 0.65 * h)))
        y2 = min(img_h, int(round(y + h + max(8.0, 0.25 * h))))
        return _green_turf_ratio(rgb[y1:y2, x1:x2]) >= 0.18

    # 4. In the lower ego-robot zone (cy > 0.72 * H), require green turf inside the box itself
    #    so reflections/letters on the gray chassis ("BOOSTER") are rejected
    if cy > 0.72 * img_h:
        ix1, iy1 = max(0, int(round(x))), max(0, int(round(y)))
        ix2, iy2 = min(img_w, int(round(x + w))), min(img_h, int(round(y + h)))
        if _green_turf_ratio(rgb[iy1:iy2, ix1:ix2]) < 0.20:
            return False

    # 5. For ground markings (Intersections, Ball, Penalty Marks), their neighborhood must sit on green turf
    pad_x = max(8.0, 0.65 * w)
    pad_y = max(8.0, 0.65 * h)
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(img_w, int(round(x + w + pad_x)))
    y2 = min(img_h, int(round(y + h + pad_y)))
    return _green_turf_ratio(rgb[y1:y2, x1:x2]) >= 0.22

def _containment_ratio(inner_box: np.ndarray, outer_box: np.ndarray) -> float:
    """Fraction of inner_box area covered by outer_box"""
    ix1 = max(float(inner_box[0]), float(outer_box[0]))
    iy1 = max(float(inner_box[1]), float(outer_box[1]))
    ix2 = min(float(inner_box[0] + inner_box[2]), float(outer_box[0] + outer_box[2]))
    iy2 = min(float(inner_box[1] + inner_box[3]), float(outer_box[1] + outer_box[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_in = max(float(inner_box[2] * inner_box[3]), 1e-6)
    return inter / area_in


def run_detector(
    img,
    cnn_cls: MyCNN,
    cnn_reg: MyCNNRegressor,
    conf_thresh: float = 0.92,
    l_inter_conf_thresh: float = 0.89,
    tx_inter_conf_thresh: float = 0.945,
    nms_iou: float = 0.25,
    agnostic_nms_iou: float = 0.30,
    max_dets: int = 8,
    max_l_intersections: int = 2,
    max_tx_intersections: int = 2,
) -> list[dict]:
    """Hybrid post-processing: clean turf anchoring + separate quotas for L vs T/X intersections"""
    base_thresh = min(conf_thresh, l_inter_conf_thresh, tx_inter_conf_thresh)
    dets = detect_on_image(img, cnn_cls, cnn_reg, conf_thresh=base_thresh, nms_iou=nms_iou)
    if not dets:
        return []

    rgb = _to_rgb_array(img)
    filtered: list[dict] = []
    for d in dets:
        x, y, w, h = d["bbox"]
        if w < 5.0 or h < 5.0:
            continue

        cname = str(d.get("class_name", "")).lower()
        score = float(d["score"])

        if "l-intersection" in cname:
            if score < l_inter_conf_thresh:
                continue
        elif "intersection" in cname:
            if score < tx_inter_conf_thresh:
                continue
        else:
            if score < conf_thresh:
                continue

        if not _is_valid_field_detection(rgb, d["bbox"], cname):
            continue

        filtered.append(d)

    filtered.sort(key=lambda d: -float(d["score"]))

    kept: list[dict] = []
    l_inter_count = 0
    tx_inter_count = 0

    for d in filtered:
        box_d = np.asarray(d["bbox"], dtype=np.float32)
        cx_d = float(box_d[0] + 0.5 * box_d[2])
        cy_d = float(box_d[1] + 0.5 * box_d[3])
        cname_d = str(d.get("class_name", "")).lower()

        is_l_inter = "l-intersection" in cname_d
        is_tx_inter = ("intersection" in cname_d) and not is_l_inter

        if is_l_inter and l_inter_count >= max_l_intersections:
            continue
        if is_tx_inter and tx_inter_count >= max_tx_intersections:
            continue

        suppress = False
        for idx_k, k in enumerate(kept):
            box_k = np.asarray(k["bbox"], dtype=np.float32)
            cx_k = float(box_k[0] + 0.5 * box_k[2])
            cy_k = float(box_k[1] + 0.5 * box_k[3])
            cname_k = str(k.get("class_name", "")).lower()

            iou = float(compute_iou(box_d[None, :], box_k[None, :])[0])
            if iou > agnostic_nms_iou:
                suppress = True
                break

            # Collapse adjacent/duplicate intersection boxes along the same corner or line (< 32 px apart)
            if "intersection" in cname_d and "intersection" in cname_k:
                if np.hypot(cx_d - cx_k, cy_d - cy_k) < 32.0:
                    suppress = True
                    break

            # Suppress spurious intersections clinging to a Robot's legs/body
            if "intersection" in cname_d and "robot" in cname_k:
                exp_robot = np.array([
                    box_k[0] - 0.35 * box_k[2],
                    box_k[1] - 0.10 * box_k[3],
                    box_k[2] * 1.70,
                    box_k[3] * 1.20,
                ], dtype=np.float32)
                if _containment_ratio(box_d, exp_robot) > 0.35:
                    suppress = True
                    break

            # Merge split Robot leg boxes belonging to the same player (always keep the larger full-body box)
            if "robot" in cname_d and "robot" in cname_k:
                area_d = float(box_d[2] * box_d[3])
                area_k = float(box_k[2] * box_k[3])
                y_ov = min(box_d[1] + box_d[3], box_k[1] + box_k[3]) - max(box_d[1], box_k[1])
                same_player = (y_ov > 0.35 * min(box_d[3], box_k[3])) and (
                    abs(cx_d - cx_k) < 0.75 * max(box_d[2], box_k[2])
                )
                if same_player or _containment_ratio(box_d, box_k) > 0.40 or _containment_ratio(box_k, box_d) > 0.40:
                    if area_d > area_k:
                        kept[idx_k] = d
                    suppress = True
                    break
                if _containment_ratio(box_k, box_d) > 0.40:
                    kept[idx_k] = d
                    suppress = True
                    break

        if not suppress:
            kept.append(d)
            if is_l_inter:
                l_inter_count += 1
            elif is_tx_inter:
                tx_inter_count += 1
            if len(kept) >= max_dets:
                break
    return kept

def mine_hard_negatives(
    train_records: list[dict],
    cnn_cls: MyCNN,
    cnn_reg: MyCNNRegressor,
    patch_hw: tuple[int, int],
    target_dtype,
    scale_01: bool,
    conf_thresh: float = 0.65,
    max_negatives: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract false-positive patches from T2 train images, prioritizing white fences, stands, and ego-robot"""
    patch_h, patch_w = patch_hw
    neg_patches = []
    for rec in train_records:
        img = get_record_image(rec)
        if isinstance(img, np.ndarray):
            pil_img = Image.fromarray(img.astype(np.uint8)).convert("RGB")
        elif isinstance(img, (str, Path)):
            pil_img = Image.open(img).convert("RGB")
        else:
            pil_img = img.convert("RGB")

        rgb = np.asarray(pil_img, dtype=np.float32)
        img_w, img_h = pil_img.size
        gt_boxes, _ = extract_gt_boxes_labels(rec)
        dets = detect_on_image(pil_img, cnn_cls, cnn_reg, conf_thresh=conf_thresh, nms_iou=0.40)

        for d in dets:
            x, y, w, h = d["bbox"]
            if w < 4 or h < 4:
                continue
            d_box = np.array([[x, y, w, h]], dtype=np.float32)
            if len(gt_boxes) > 0:
                ious = compute_iou(np.repeat(d_box, len(gt_boxes), axis=0), gt_boxes)
                if float(np.max(ious)) >= 0.15:
                    continue

            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(img_w, int(round(x + w)))
            y2 = min(img_h, int(round(y + h)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            crop = pil_img.crop((x1, y1, x2, y2)).resize((patch_w, patch_h), Image.BILINEAR)
            arr = np.asarray(crop, dtype=np.float32)
            if scale_01:
                arr = arr / 255.0

            # Boost priority for false positives off the turf (white advertising fence, stands, ego-robot)
            # Do NOT over-penalize intersections so true intersections keep high confidence
            priority = float(d["score"])
            cname = str(d.get("class_name", "")).lower()
            if not _is_valid_field_detection(rgb, d["bbox"], cname):
                priority += 0.30

            neg_patches.append((priority, arr.astype(target_dtype)))

    if not neg_patches:
        return np.zeros((0, patch_h, patch_w, 3), dtype=target_dtype), np.zeros((0,), dtype=np.int64)

    neg_patches.sort(key=lambda item: -item[0])
    selected = np.stack([p[1] for p in neg_patches[:max_negatives]], axis=0)
    labels = np.full((len(selected),), int(BACKGROUND_CLASS_ID), dtype=np.int64)
    return selected, labels


def augment_cls_patches(x_patches: np.ndarray, y_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal flip for all classes + 90/180/270 rotations for isotropic field classes (intersections, ball, penalty)"""
    x_flip = x_patches[:, :, ::-1, :].copy()
    xs = [x_patches, x_flip]
    ys = [y_labels, y_labels]

    rot_mask = np.array([_is_rotational_field_class(int(c)) for c in y_labels], dtype=bool)
    if np.any(rot_mask):
        x_rot_base = np.concatenate([x_patches[rot_mask], x_flip[rot_mask]], axis=0)
        y_rot_base = np.concatenate([y_labels[rot_mask], y_labels[rot_mask]], axis=0)
        for k in (1, 2, 3):
            xs.append(np.rot90(x_rot_base, k=k, axes=(1, 2)).copy())
            ys.append(y_rot_base.copy())

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def augment_horizontal_flip_reg(
    x_patches: np.ndarray,
    x_cls: np.ndarray,
    y_offsets: np.ndarray,
    crop_boxes: np.ndarray,
    gt_boxes: np.ndarray
):
    """double regression patches via horizontal flip with geometrically consistent boxes and offsets"""
    x_flip = x_patches[:, :, ::-1, :].copy()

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


def _train_cls_epochs(
    cnn_cls: MyCNN,
    x_data: np.ndarray,
    y_data: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    bg_weight: float = 1.12,
    stage_name: str = "Stage 1",
) -> list[float]:
    x_aug, y_aug = augment_cls_patches(x_data, y_data)
    x_tensor = cnn_cls._preprocess(x_aug, fit=False)

    class_to_idx = {int(c): i for i, c in enumerate(cnn_cls.classes)}
    y_idx = torch.tensor([class_to_idx[int(c)] for c in y_aug], dtype=torch.long)

    weights = np.ones(len(cnn_cls.classes), dtype=np.float32)
    if int(BACKGROUND_CLASS_ID) in class_to_idx:
        weights[class_to_idx[int(BACKGROUND_CLASS_ID)]] = bg_weight
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=cnn_cls.device))

    optimizer = torch.optim.Adam(cnn_cls.net.parameters(), lr=lr, weight_decay=5e-4)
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
        print(f"  [CLS {stage_name}] Epoch {epoch:02d}/{epochs} - Loss: {epoch_loss:.4f}")

    cnn_cls.net.eval()
    return loss_history


def finetune_classifier_with_hnm(
    cnn_cls: MyCNN,
    cnn_reg: MyCNNRegressor,
    train_records: list[dict],
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    lr: float = 5e-5,
    batch_size: int = 64,
) -> tuple[MyCNN, list[float]]:
    """Balanced 2-stage fine-tuning with isotropic field augmentation and non-turf Hard Negative Mining"""
    e1 = max(2, (epochs + 1) // 2)
    e2 = max(2, epochs - e1)

    losses_1 = _train_cls_epochs(
        cnn_cls, x_train, y_train, epochs=e1, lr=lr, batch_size=batch_size,
        bg_weight=1.05, stage_name="Stage 1 (Initial)"
    )

    scale_01 = bool(np.issubdtype(x_train.dtype, np.floating) and float(x_train.max()) <= 1.0)
    max_hn = max(60, len(x_train))
    x_hn, y_hn = mine_hard_negatives(
        train_records,
        cnn_cls,
        cnn_reg,
        patch_hw=(x_train.shape[1], x_train.shape[2]),
        target_dtype=x_train.dtype,
        scale_01=scale_01,
        conf_thresh=0.65,
        max_negatives=max_hn,
    )
    print(f"  [HNM] Mined {len(x_hn)} hard-negative background patches (cap={max_hn}).")

    class_to_idx = {int(c): i for i, c in enumerate(cnn_cls.classes)}
    if len(x_hn) > 0 and int(BACKGROUND_CLASS_ID) in class_to_idx:
        x_combined = np.concatenate([x_train, x_hn], axis=0)
        y_combined = np.concatenate([y_train, y_hn], axis=0)
    else:
        x_combined, y_combined = x_train, y_train

    losses_2 = _train_cls_epochs(
        cnn_cls, x_combined, y_combined, epochs=e2, lr=lr * 0.6, batch_size=batch_size,
        bg_weight=1.15, stage_name="Stage 2 + HNM"
    )
    return cnn_cls, losses_1 + losses_2


def finetune_regressor(
    cnn_reg: MyCNNRegressor,
    x_patches: np.ndarray,
    x_cls: np.ndarray,
    y_offsets: np.ndarray,
    crop_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    epochs: int = 10,
    lr: float = 1e-4,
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
    optimizer = torch.optim.Adam(cnn_reg.net.parameters(), lr=lr, weight_decay=5e-4)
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

            loss = l1 + 0.25 * iou_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)

        epoch_loss = total_loss / len(x_tensor)
        loss_history.append(epoch_loss)
        if epoch % 2 == 0 or epoch == epochs:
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
            "lr": getattr(cnn_reg, "lr", 1e-4),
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
    conf_thresh: float = 0.92,
    l_inter_conf_thresh: float = 0.89,
    tx_inter_conf_thresh: float = 0.945,
    iou_thresh: float = 0.50
) -> tuple[dict, dict[int, list[dict]]]:
    """evaluate patch-level classification/regression and full-image detection metrics"""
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

    x_reg_p, x_reg_c, _, crop_test, gt_test = reg_test
    x_reg_c_oh = ensure_onehot(x_reg_c)
    pred_offsets = cnn_reg.predict(x_reg_p, x_reg_c_oh)
    decoded_test = decode_boxes(pred_offsets, crop_test)
    patch_reg_miou = float(np.mean(compute_iou(decoded_test, gt_test)))

    all_dets_by_cls = {cid: [] for cid in range(1, 8)}
    gt_count_by_cls = {cid: 0 for cid in range(1, 8)}
    matched_ious = []
    total_tp, total_fp, total_gt = 0, 0, 0
    dets_by_task: dict[int, list[dict]] = {}

    for rec in test_records:
        tid = int(rec["task_id"])
        img = get_record_image(rec)
        gt_boxes, gt_labels = extract_gt_boxes_labels(rec)

        dets = run_detector(
            img, cnn_cls, cnn_reg,
            conf_thresh=conf_thresh,
            l_inter_conf_thresh=l_inter_conf_thresh,
            tx_inter_conf_thresh=tx_inter_conf_thresh,
            nms_iou=0.25
        )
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
    axes[0].set_title("MyCNN Fine-Tuning Loss (with HNM + Rotations)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(range(1, len(reg_losses) + 1), reg_losses, marker="s", color="#ff7f0e", linewidth=2)
    axes[1].set_title("MyCNNRegressor Fine-Tuning Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Smooth L1 + 0.25 * IoU Loss")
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
    rects2 = ax.bar(x + width / 2, ft_vals, width, label="Fine-Tuned (T2 + HNM)", color="#1c42a1")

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
    """plot side-by-side Zero-Shot vs Fine-Tuned predictions on the 5 unseen test images"""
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
    parser.add_argument("--cls_epochs", type=int, default=10)
    parser.add_argument("--reg_epochs", type=int, default=10)
    parser.add_argument("--conf_thresh", type=float, default=0.92)
    parser.add_argument("--l_inter_conf_thresh", type=float, default=0.89)
    parser.add_argument("--tx_inter_conf_thresh", type=float, default=0.945)
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    verified_records = load_verified_records(args.json_path, args.batch_dir, VERIFIED_TASK_IDS)
    print(f"loaded {len(verified_records)} verified task on T2: {[r['task_id'] for r in verified_records]}")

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
        cnn_cls, cnn_reg, test_records, cls_test, reg_test,
        conf_thresh=args.conf_thresh,
        l_inter_conf_thresh=args.l_inter_conf_thresh,
        tx_inter_conf_thresh=args.tx_inter_conf_thresh,
    )
    for k, v in zs_metrics.items():
        print(f"  {k:16s}: {v:.4f}")

    # Fine-Tuning on T2 train split (with isotropic field rotations + non-turf Hard Negative Mining)
    print("\n--- start FINE-TUNING on T2 train set ---")
    cnn_cls, cls_losses = finetune_classifier_with_hnm(
        cnn_cls, cnn_reg, train_records, cls_train[0], cls_train[1], epochs=args.cls_epochs, lr=5e-5
    )
    cnn_reg, reg_losses = finetune_regressor(cnn_reg, *reg_train, epochs=args.reg_epochs, lr=1e-4)

    cnn_cls.save("results/part2_cnn_cls_ft.pth")
    save_regressor_weights(cnn_reg, "results/part2_cnn_reg_ft.pth")
    print("weights fine-tuned saved in 'results/part2_cnn_cls_ft.pth' and 'results/part2_cnn_reg_ft.pth'.")

    # Post Fine-Tuning Evaluation
    print("\n--- evaluation POST FINE-TUNING on Test Set T2 ---")
    ft_metrics, ft_test_dets = evaluate_models(
        cnn_cls, cnn_reg, test_records, cls_test, reg_test,
        conf_thresh=args.conf_thresh,
        l_inter_conf_thresh=args.l_inter_conf_thresh,
        tx_inter_conf_thresh=args.tx_inter_conf_thresh,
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

    # Confidence threshold sensitivity sweep on Fine-Tuned model
    print("\n=== Confidence Threshold Sweep (Fine-Tuned on T2 test set) ===")
    print(f"{'ConfThresh':<12} | {'Precision':>10} | {'Recall':>10} | {'F1':>10} | {'mIoU':>10} | {'mAP@0.5':>10}")
    print("-" * 74)
    for th in (0.85, 0.90, 0.92, 0.95, 0.97):
        m_th, _ = evaluate_models(
            cnn_cls, cnn_reg, test_records, cls_test, reg_test,
            conf_thresh=th,
            l_inter_conf_thresh=min(th, args.l_inter_conf_thresh),
            tx_inter_conf_thresh=min(th + 0.025, 0.96),
        )
        print(
            f"{th:<12.2f} | {m_th['precision']:10.4f} | {m_th['recall']:10.4f} | "
            f"{m_th['f1']:10.4f} | {m_th['miou']:10.4f} | {m_th['mAP_50']:10.4f}"
        )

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

    # save visual inspection images post fine-tuning ONLY for the 5 unseen test images
    vis_ft_dir = results_dir / "t2_visual_inspection_ft"
    if vis_ft_dir.exists():
        for old_png in vis_ft_dir.glob("*.png"):
            old_png.unlink()
    vis_ft_dir.mkdir(parents=True, exist_ok=True)
    for rec in test_records:
        tid = rec["task_id"]
        img = get_record_image(rec)
        dets = ft_test_dets[int(tid)]
        save_visual_inspection(img, dets, vis_ft_dir / f"t2_vis_ft_{tid}.png")

    print(f"\n5 test images post fine-tuning saved in '{vis_ft_dir}/'.")
    print("plots saved in 'results/':")
    print("  - results/t2_finetune_losses.png")
    print("  - results/t2_metrics_comparison.png")
    print("  - results/t2_before_after_test.png")


if __name__ == "__main__":
    main()