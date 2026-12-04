import argparse
import io
import json
import os
from pathlib import Path
import numpy as np
from regression_model import MyCNNRegressor
import torch
import requests
from PIL import Image, ImageDraw

from classification_model import MyCNN
from regression_dataset import compute_iou, decode_boxes, one_hot_classes
from dataset_part2 import CLASS_NAMES, BACKGROUND_CLASS_ID, load_t2_images
from train_part2 import load_regressor


def predict_classes_and_probs(cnn: MyCNN, x_crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """return the predicted class and the softmax (0..1) using MyCNN """
    x_tensor = cnn._preprocess(x_crops, fit=False)
    cnn.net.eval()
    preds_all, probs_all = [], []

    with torch.no_grad():
        for i in range(0, len(x_tensor), 256):
            bx = x_tensor[i : i + 256].to(cnn.device)
            logits = cnn.net(bx)
            probs = torch.softmax(logits, dim=1)
            max_probs, max_idx = torch.max(probs, dim=1)
            preds_all.append(cnn.classes[max_idx.cpu().numpy()])
            probs_all.append(max_probs.cpu().numpy())

    return np.concatenate(preds_all, axis=0), np.concatenate(probs_all, axis=0)


def generate_proposals(img_w: int, img_h: int, stride_ratio: float = 0.35) -> np.ndarray:
    """
    generate a multi-scale grid with objects:
    - square (AR=1.0): ball, discs, nearby intersections
    - vertical (AR=0.45): Booster T2 robots, goalposts
    - horizontal (AR=1.8): L/T/X-shaped intersections viewed in perspective
    """
    configs = [
        (1.0, [0.035, 0.055, 0.085, 0.13, 0.19]),   # squares
        (0.45, [0.10, 0.16, 0.26, 0.38, 0.55]),     # verticals (robot and poles)
        (1.8, [0.03, 0.05, 0.08])                  # horizontal (line intersections)
    ]

    boxes = []
    for ar, h_ratios in configs:
        for hr in h_ratios:
            win_h = max(16, int(round(img_h * hr)))
            win_w = max(16, int(round(win_h * ar)))
            if win_w >= img_w or win_h >= img_h:
                continue

            step_x = max(8, int(round(win_w * stride_ratio)))
            step_y = max(8, int(round(win_h * stride_ratio)))

            xs = list(range(0, img_w - win_w + 1, step_x))
            if xs[-1] != img_w - win_w:
                xs.append(img_w - win_w)

            ys = list(range(0, img_h - win_h + 1, step_y))
            if ys[-1] != img_h - win_h:
                ys.append(img_h - win_h)

            for y in ys:
                for x in xs:
                    boxes.append([float(x), float(y), float(win_w), float(win_h)])

    return np.array(boxes, dtype=np.float32)


def nms_per_class(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.35
) -> list[int]:
    """Apply Non-Maximum Suppression for each class"""
    keep_indices = []
    for cls_id in np.unique(class_ids):
        cls_mask = np.where(class_ids == cls_id)[0]
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]

        order = np.argsort(-cls_scores)
        while len(order) > 0:
            best = order[0]
            keep_indices.append(int(cls_mask[best]))
            if len(order) == 1:
                break

            rest = order[1:]
            ious = compute_iou(np.repeat(cls_boxes[best][None, :], len(rest), axis=0), cls_boxes[rest])
            order = rest[ious <= iou_thresh]

    return keep_indices


def suppress_contained_or_close(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iomin_thresh: float = 0.45
) -> list[int]:
    """delete duplicate bounding boxes of the same class contained within one another or very close"""
    keep = []
    order = np.argsort(-scores)
    for idx in order:
        b = boxes[idx]
        area_b = max(1.0, b[2] * b[3])
        suppress = False
        for k in keep:
            if class_ids[k] != class_ids[idx]:
                continue
            bk = boxes[k]
            area_k = max(1.0, bk[2] * bk[3])
            ix1 = max(b[0], bk[0])
            iy1 = max(b[1], bk[1])
            ix2 = min(b[0] + b[2], bk[0] + bk[2])
            iy2 = min(b[1] + b[3], bk[1] + bk[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / min(area_b, area_k) > iomin_thresh:
                suppress = True
                break
        if not suppress:
            keep.append(int(idx))
    return keep


def detect_on_image(
    img: Image.Image,
    cnn_cls: MyCNN,
    cnn_reg: MyCNNRegressor,
    conf_thresh: float = 0.95,
    nms_iou: float = 0.25
) -> list[dict]:
    img_w, img_h = img.size
    proposals = generate_proposals(img_w, img_h)

    patches = np.empty((len(proposals), 32, 32, 3), dtype=np.float32)
    for i, (x, y, w, h) in enumerate(proposals):
        crop = img.crop((int(x), int(y), int(x + w), int(y + h))).resize((32, 32), Image.Resampling.BILINEAR)
        patches[i] = np.asarray(crop, dtype=np.float32) / 255.0

    pred_cls, pred_probs = predict_classes_and_probs(cnn_cls, patches)

    fg_mask = (pred_cls != BACKGROUND_CLASS_ID) & (pred_probs >= conf_thresh)
    if not np.any(fg_mask):
        return []

    fg_patches = patches[fg_mask]
    fg_proposals = proposals[fg_mask]
    fg_cls = pred_cls[fg_mask]
    fg_scores = pred_probs[fg_mask]

    fg_onehot = one_hot_classes(fg_cls - 1, num_classes=7)
    offsets = cnn_reg.predict(fg_patches, fg_onehot)
    refined_boxes = decode_boxes(offsets, fg_proposals)

    x1 = np.clip(refined_boxes[:, 0], 0.0, img_w - 1.0)
    y1 = np.clip(refined_boxes[:, 1], 0.0, img_h - 1.0)
    x2 = np.clip(refined_boxes[:, 0] + refined_boxes[:, 2], x1 + 1.0, float(img_w))
    y2 = np.clip(refined_boxes[:, 1] + refined_boxes[:, 3], y1 + 1.0, float(img_h))
    refined_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

    keep = nms_per_class(refined_boxes, fg_scores, fg_cls, iou_thresh=nms_iou)

    if len(keep) > 1:
        sub_keep = suppress_contained_or_close(
            refined_boxes[keep], fg_scores[keep], fg_cls[keep], iomin_thresh=0.45
        )
        keep = [keep[i] for i in sub_keep]

    if len(keep) > 1:
        keep_boxes = refined_boxes[keep]
        keep_scores = fg_scores[keep]
        order = np.argsort(-keep_scores)
        final_keep = []
        while len(order) > 0:
            best = order[0]
            final_keep.append(keep[best])
            if len(order) == 1:
                break
            rest = order[1:]
            ious = compute_iou(np.repeat(keep_boxes[best][None, :], len(rest), axis=0), keep_boxes[rest])
            order = rest[ious <= 0.50]
        keep = final_keep

    detections = []
    for idx in keep:
        detections.append({
            "class_id": int(fg_cls[idx]),
            "class_name": CLASS_NAMES[int(fg_cls[idx])],
            "score": float(fg_scores[idx]),
            "bbox": refined_boxes[idx].tolist(),
        })
    return detections


def create_ls_annotation(
    img_class: str,
    img_width: int,
    img_height: int,
    bbox_x: float,
    bbox_y: float,
    bbox_w: float,
    bbox_h: float
) -> dict:
    return {
        "from_name": "bbox",
        "to_name": "image",
        "image_rotation": 0,
        "origin": "prediction",
        "type": "rectanglelabels",
        "original_width": img_width,
        "original_height": img_height,
        "value": {
            "x": bbox_x,
            "y": bbox_y,
            "width": bbox_w,
            "height": bbox_h,
            "rotation": 0,
            "rectanglelabels": [img_class]
        }
    }


def save_visual_inspection(img: Image.Image, detections: list[dict], out_path: Path) -> None:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    for det in detections:
        x, y, w, h = det["bbox"]
        label = f"{det['class_name']} ({det['score']:.2f})"
        draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
        draw.text((x + 2, max(0, y - 14)), label, fill="yellow")
    vis.save(out_path)


def resolve_ls_task_ids(ls, base_url: str, batch_id: str, records: list[dict], project_id: int | None = None) -> dict[int, int]:
    """Match each local record['task_id'] (e.g. 3451) to the real LabelStudio task ID (e.g. 14070) via image similarity."""
    project_ids = [project_id] if project_id is not None else [p.id for p in ls.projects.list()]
    batch_tasks = []
    for pid in project_ids:
        for t in ls.tasks.list(project=pid):
            data = t.data or {}
            if data.get("batch_id") == batch_id:
                batch_tasks.append(t)
        if batch_tasks:
            break

    if not batch_tasks:
        raise RuntimeError(f"Nessun task trovato su LabelStudio con batch_id='{batch_id}'.")

    print(f"Trovati {len(batch_tasks)} task su LabelStudio per '{batch_id}'. Allineamento ID in corso...")
    local_thumbs = {
        rec["task_id"]: np.asarray(rec["image"].resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
        for rec in records
    }

    remote_thumbs = {}
    for t in batch_tasks:
        img_url = t.data.get("image", "")
        if img_url.startswith("/"):
            img_url = base_url.rstrip("/") + img_url
        headers = ls._client_wrapper.get_headers() if hasattr(ls._client_wrapper, "get_headers") else {}
        resp = requests.get(img_url, headers=headers, timeout=30)
        resp.raise_for_status()
        r_img = Image.open(io.BytesIO(resp.content)).convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        remote_thumbs[t.id] = np.asarray(r_img, dtype=np.float32)

    id_map: dict[int, int] = {}
    used_remote = set()
    for local_id, l_arr in local_thumbs.items():
        best_remote_id = None
        best_dist = float("inf")
        for remote_id, r_arr in remote_thumbs.items():
            if remote_id in used_remote:
                continue
            dist = float(np.mean(np.abs(l_arr - r_arr)))
            if dist < best_dist:
                best_dist = dist
                best_remote_id = remote_id
        used_remote.add(best_remote_id)
        id_map[local_id] = best_remote_id

    return id_map


def main():
    parser = argparse.ArgumentParser(description="Auto-label T2 batch using trained CNN detector + regressor")
    parser.add_argument("--batch_dir", type=str, default="t2_batch")
    parser.add_argument("--out_dir", type=str, default="t2_predictions")
    parser.add_argument("--batch_id", type=str, default="batch-282")
    parser.add_argument("--project_id", type=int, default=None)
    parser.add_argument("--conf_thresh", type=float, default=0.95)
    parser.add_argument("--nms_iou", type=float, default=0.25)
    parser.add_argument("--upload", action="store_true", help="load also the predictions on LabelStudio")
    args = parser.parse_args()

    base_url = "https://remotelabs.uniroma1.it/labelstudio"
    cnn_cls = MyCNN.load("results/part2_cnn_cls.pth")
    cnn_reg = load_regressor("results/part2_cnn_reg.pth")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    vis_dir = Path("results/t2_visual_inspection")
    vis_dir.mkdir(parents=True, exist_ok=True)

    records = load_t2_images(args.batch_dir)

    ls = None
    id_map = {rec["task_id"]: rec["task_id"] for rec in records}
    if args.upload:
        from label_studio_sdk import LabelStudio
        api_key = os.environ.get("LS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("set the LS_API_KEY before using --upload.")
        ls = LabelStudio(base_url=base_url, api_key=api_key)
        id_map = resolve_ls_task_ids(ls, base_url, args.batch_id, records, project_id=args.project_id)
        with open(out_dir / "id_mapping.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in id_map.items()}, f, indent=2)

    print(f"start inference on {len(records)} images T2...")
    for i, rec in enumerate(records):
        local_id = rec["task_id"]
        task_id = id_map[local_id]
        img = rec["image"]
        width, height = rec["width"], rec["height"]

        detections = detect_on_image(
            img, cnn_cls, cnn_reg, conf_thresh=args.conf_thresh, nms_iou=args.nms_iou
        )

        annotation_result = []
        for det in detections:
            x, y, w, h = det["bbox"]
            ann = create_ls_annotation(
                img_class=det["class_name"],
                img_width=width,
                img_height=height,
                bbox_x=(x / width) * 100.0,
                bbox_y=(y / height) * 100.0,
                bbox_w=(w / width) * 100.0,
                bbox_h=(h / height) * 100.0
            )
            annotation_result.append(ann)

        pred_file = out_dir / f"{task_id}_pred.json"
        with open(pred_file, "w", encoding="utf-8") as f:
            for ann in annotation_result:
                f.write(json.dumps(ann) + "\n")

        if i < 15:
            save_visual_inspection(img, detections, vis_dir / f"t2_vis_{task_id}.png")

        if ls is not None:
            ls.annotations.create(
                id=task_id,
                result=annotation_result,
                was_cancelled=False,
                ground_truth=False
            )

        print(f"local {local_id} -> LS task {task_id}: found {len(detections)} detection -> saved {pred_file.name}")

    print(f"\n done! file ready in '{out_dir}/' and images in '{vis_dir}/'.")


if __name__ == "__main__":
    main()