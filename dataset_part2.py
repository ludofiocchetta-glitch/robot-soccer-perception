import glob
import json
import os
import re
import numpy as np
from PIL import Image
from datasets import load_dataset

from regression_dataset import (
    compute_iou,
    encode_boxes,
    sample_jittered_box
)

# add class 0 = background for the detector
CLASS_NAMES = [
    "Background",       # 0
    "Ball",             # 1
    "Goalpost",         # 2
    "Robot",            # 3
    "L-Intersections",  # 4
    "Penalty Marks",    # 5
    "T-Intersections",  # 6
    "X-Intersections"   # 7
]
BACKGROUND_CLASS_ID = 0

# map for the LabelStudio's names
NORMALIZED_LABEL_TO_ID = {
    "ball": 1,
    "goalpost": 2,
    "robot": 3,
    "l-intersection": 4,
    "l-intersections": 4,
    "penalty mark": 5,
    "penalty marks": 5,
    "t-intersection": 6,
    "t-intersections": 6,
    "x-intersection": 7,
    "x-intersections": 7
}


def label_name_to_id(name: str) -> int:
    key = name.strip().lower()
    if key in NORMALIZED_LABEL_TO_ID:
        return NORMALIZED_LABEL_TO_ID[key]
    raise ValueError(f"Label doesn't recognize: '{name}'")


def sample_background_boxes(
    gt_boxes: np.ndarray,
    img_w: int,
    img_h: int,
    rng: np.random.Generator,
    num_samples: int = 3,
    max_iou: float = 0.10
) -> list[tuple[int, int, int, int]]:
    """
    sample background random windows with dimension and aspect ratio realistics
    ensuring IoU < max_iou with respect to all the ground-truth boxes in the image
    """
    bg_crops = []
    # typical aspect ratio
    aspect_ratios = [0.35, 0.5, 0.75, 1.0, 1.35, 1.8]

    attempts = 0
    max_attempts = num_samples * 25

    while len(bg_crops) < num_samples and attempts < max_attempts:
        attempts += 1
        base_size = float(rng.uniform(24.0, min(180.0, img_w * 0.35, img_h * 0.45)))
        ar = float(rng.choice(aspect_ratios))

        w = int(round(np.clip(base_size * np.sqrt(ar), 12, img_w - 1)))
        h = int(round(np.clip(base_size / np.sqrt(ar), 12, img_h - 1)))

        if img_w - w <= 1 or img_h - h <= 1:
            continue

        x1 = int(rng.integers(0, img_w - w))
        y1 = int(rng.integers(0, img_h - h))
        cand = np.array([[float(x1), float(y1), float(w), float(h)]], dtype=np.float32)

        if len(gt_boxes) > 0:
            ious = compute_iou(np.repeat(cand, len(gt_boxes), axis=0), gt_boxes)
            if float(np.max(ious)) >= max_iou:
                continue

        bg_crops.append((x1, y1, x1 + w, y1 + h))

    return bg_crops


def load_classification_with_bg(
    split_name: str = "train",
    max_samples: int | None = None,
    img_size: tuple[int, int] = (32, 32),
    margin_ratio: float = 0.05,
    bg_per_image: int = 3,
    max_bg_iou: float = 0.10,
    streaming: bool = True,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    load a split of HSLVision returning (x, y) with 8 classes:
    0..6 = objects, 7 = Background.
    """
    ds = load_dataset("whirlwind-ams/hslvision", split=split_name, streaming=streaming)
    if max_samples is not None:
        ds = ds.take(max_samples)

    rng = np.random.default_rng(seed)
    x_crops = []
    y_labels = []

    for sample in ds:
        image: Image.Image = sample["image"].convert("RGB")
        dim_w = sample["width"]
        dim_h = sample["height"]
        objects = sample["objects"]

        gt_list = []
        for bbox, category in zip(objects["bbox"], objects["category"]):
            x, y, w, h = [float(v) for v in bbox]
            gt_list.append([x, y, max(w, 1.0), max(h, 1.0)])

            pad_w = w * margin_ratio
            pad_h = h * margin_ratio

            x1 = max(0, int(round(x - pad_w)))
            y1 = max(0, int(round(y - pad_h)))
            x2 = min(dim_w, int(round(x + w + pad_w)))
            y2 = min(dim_h, int(round(y + h + pad_h)))
            if x2 <= x1 or y2 <= y1:
                continue

            crop = image.crop((x1, y1, x2, y2)).resize(img_size, Image.Resampling.BILINEAR)
            x_crops.append(np.asarray(crop, dtype=np.float32) / 255.0)
            y_labels.append(int(category))

        # add background crops
        gt_arr = np.array(gt_list, dtype=np.float32) if gt_list else np.empty((0, 4), dtype=np.float32)
        bg_boxes = sample_background_boxes(
            gt_arr, dim_w, dim_h, rng, num_samples=bg_per_image, max_iou=max_bg_iou
        )
        for bx1, by1, bx2, by2 in bg_boxes:
            crop = image.crop((bx1, by1, bx2, by2)).resize(img_size, Image.Resampling.BILINEAR)
            x_crops.append(np.asarray(crop, dtype=np.float32) / 255.0)
            y_labels.append(BACKGROUND_CLASS_ID)

    return np.array(x_crops, dtype=np.float32), np.array(y_labels, dtype=np.int64)


def load_t2_images(batch_dir: str = "t2_batch") -> list[dict]:
    """
    load all the images in t2_batch/ sorted for task_id.
    """
    records = []
    img_paths = sorted(
        glob.glob(os.path.join(batch_dir, "*.jpg")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
    )
    for img_path in img_paths:
        task_id = int(os.path.splitext(os.path.basename(img_path))[0])
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        w, h = img.size
        records.append({
            "task_id": task_id,
            "image_path": img_path,
            "image": img,
            "width": w,
            "height": h
        })
    return records


def _extract_boxes_from_ls_task(task_dict: dict, img_w: int, img_h: int) -> tuple[list[list[float]], list[int]]:
    """
    extract [x, y, w, h] in pixel and class_id (0..6) from the manual annotations of a LabelStudio task.
    """
    annotations = task_dict.get("annotations", [])
    valid_anns = [a for a in annotations if not a.get("was_cancelled", False)]
    if not valid_anns:
        return [], []

    # take the manual annotation more recent for the task
    latest_ann = valid_anns[-1]
    bboxes, class_ids = [], []

    for item in latest_ann.get("result", []):
        if item.get("type") != "rectanglelabels":
            continue
        val = item.get("value", {})
        labels = val.get("rectanglelabels", [])
        if not labels:
            continue

        cls_id = label_name_to_id(labels[0])
        orig_w = float(item.get("original_width", img_w))
        orig_h = float(item.get("original_height", img_h))

        x = (float(val["x"]) / 100.0) * orig_w
        y = (float(val["y"]) / 100.0) * orig_h
        w = (float(val["width"]) / 100.0) * orig_w
        h = (float(val["height"]) / 100.0) * orig_h

        x1 = float(np.clip(x, 0.0, img_w - 1.0))
        y1 = float(np.clip(y, 0.0, img_h - 1.0))
        x2 = float(np.clip(x + w, x1 + 1.0, float(img_w)))
        y2 = float(np.clip(y + h, y1 + 1.0, float(img_h)))

        if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
            bboxes.append([x1, y1, x2 - x1, y2 - y1])
            class_ids.append(cls_id)

    return bboxes, class_ids


def parse_labelstudio_t2(
    batch_dir: str = "t2_batch",
    exported_json_path: str | None = None,
) -> list[dict]:
    """
    load the T2 images with verified manual annotations on LabelStudio,
    support both a unique file JSON exported from the Web GUI of LabelStudio
    and the {task_id}.json reloaded in batch_dir.
    """
    task_map: dict[int, dict] = {}

    if exported_json_path is not None and os.path.exists(exported_json_path):
        with open(exported_json_path, "r", encoding="utf-8") as f:
            exported = json.load(f)
        for task in exported:
            tid = task.get("id")
            if tid is None:
                img_url = task.get("data", {}).get("image", "")
                m = re.search(r"(\d+)\.(?:jpg|jpeg|png)", img_url)
                if m:
                    tid = int(m.group(1))
            if tid is not None:
                task_map[int(tid)] = task
    else:
        for json_path in glob.glob(os.path.join(batch_dir, "*.json")):
            stem = os.path.splitext(os.path.basename(json_path))[0]
            if not stem.isdigit():
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                task_map[int(stem)] = json.load(f)

    labeled_records = []
    for tid in sorted(task_map.keys()):
        img_path = os.path.join(batch_dir, f"{tid}.jpg")
        if not os.path.exists(img_path):
            continue

        with Image.open(img_path) as im:
            img = im.convert("RGB")
        img_w, img_h = img.size

        bboxes, class_ids = _extract_boxes_from_ls_task(task_map[tid], img_w, img_h)
        if not bboxes:
            continue

        labeled_records.append({
            "task_id": tid,
            "image_path": img_path,
            "image": img,
            "width": img_w,
            "height": img_h,
            "bboxes": np.array(bboxes, dtype=np.float32),
            "class_ids": np.array(class_ids, dtype=np.int64)
        })

    return labeled_records


def build_t2_datasets(
    labeled_records: list[dict],
    train_ratio: float = 0.70,
    img_size: int = 32,
    margin_ratio: float = 0.05,
    bg_per_image: int = 3,
    reg_samples_per_box: int = 3,
    seed: int = 42
) -> dict:
    """
    split the records T2 manually labeled in train and test at the whole image livel
    and construct the dataset for classification and regression
    """
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labeled_records))
    n_train = max(1, int(round(len(labeled_records) * train_ratio)))

    splits = {
        "train": [labeled_records[i] for i in indices[:n_train]],
        "test": [labeled_records[i] for i in indices[n_train:]]
    }

    output = {}
    for split_name, records in splits.items():
        x_cls, y_cls = [], []
        patches_reg, cls_reg, crop_reg, gt_reg = [], [], [], []

        for rec in records:
            img: Image.Image = rec["image"]
            img_w, img_h = rec["width"], rec["height"]
            bboxes = rec["bboxes"]
            class_ids = rec["class_ids"]

            for gt_box, cls_id in zip(bboxes, class_ids):
                x, y, w, h = gt_box

                # crop for classification
                pad_w, pad_h = w * margin_ratio, h * margin_ratio
                x1 = max(0, int(round(x - pad_w)))
                y1 = max(0, int(round(y - pad_h)))
                x2 = min(img_w, int(round(x + w + pad_w)))
                y2 = min(img_h, int(round(y + h + pad_h)))
                if x2 > x1 and y2 > y1:
                    crop = img.crop((x1, y1, x2, y2)).resize((img_size, img_size), Image.Resampling.BILINEAR)
                    x_cls.append(np.asarray(crop, dtype=np.float32) / 255.0)
                    y_cls.append(int(cls_id))

                # patch jitterati for regression
                for _ in range(reg_samples_per_box):
                    c_box = sample_jittered_box(gt_box, img_w, img_h, rng)
                    cx1, cy1 = int(round(c_box[0])), int(round(c_box[1]))
                    cx2 = max(cx1 + 1, min(img_w, int(round(c_box[0] + c_box[2]))))
                    cy2 = max(cy1 + 1, min(img_h, int(round(c_box[1] + c_box[3]))))
                    actual_crop = np.array(
                        [float(cx1), float(cy1), float(cx2 - cx1), float(cy2 - cy1)],
                        dtype=np.float32,
                    )
                    patch = img.crop((cx1, cy1, cx2, cy2)).resize((img_size, img_size), Image.Resampling.BILINEAR)
                    patches_reg.append(np.asarray(patch, dtype=np.float32) / 255.0)
                    cls_reg.append(int(cls_id))
                    crop_reg.append(actual_crop)
                    gt_reg.append(gt_box)

            # background crop for the classificator
            bg_boxes = sample_background_boxes(bboxes, img_w, img_h, rng, num_samples=bg_per_image)
            for bx1, by1, bx2, by2 in bg_boxes:
                crop = img.crop((bx1, by1, bx2, by2)).resize((img_size, img_size), Image.Resampling.BILINEAR)
                x_cls.append(np.asarray(crop, dtype=np.float32) / 255.0)
                y_cls.append(BACKGROUND_CLASS_ID)

        crop_arr = np.stack(crop_reg, axis=0) if crop_reg else np.empty((0, 4), dtype=np.float32)
        gt_arr = np.stack(gt_reg, axis=0) if gt_reg else np.empty((0, 4), dtype=np.float32)
        targets_arr = encode_boxes(gt_arr, crop_arr) if len(gt_arr) > 0 else np.empty((0, 4), dtype=np.float32)

        output[split_name] = {
            "records": records,
            "cls": (
                np.array(x_cls, dtype=np.float32),
                np.array(y_cls, dtype=np.int64)
            ),
            "reg": (
                np.stack(patches_reg, axis=0) if patches_reg else np.empty((0, img_size, img_size, 3), dtype=np.float32),
                np.array(cls_reg, dtype=np.int64),
                targets_arr,
                crop_arr,
                gt_arr
            )
        }

    return output


if __name__ == "__main__":
    x_bg, y_bg = load_classification_with_bg(split_name="train", max_samples=20, bg_per_image=3)
    print(f"[HSLVision + BG] x shape: {x_bg.shape}, y shape: {y_bg.shape}")
    print(f"[HSLVision + BG] counting classes (0 bg, 1..7 obj): {np.unique(y_bg, return_counts=True)}")

    if os.path.isdir("t2_batch"):
        t2_imgs = load_t2_images("t2_batch")
        print(f"[T2 Batch] found images in t2_batch/: {len(t2_imgs)}")