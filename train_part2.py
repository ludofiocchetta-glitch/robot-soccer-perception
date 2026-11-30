import argparse
from pathlib import Path
import numpy as np
import torch

from classification_model import MyCNN
from regression_model import MyCNNRegressor, CNNRegNet
from regression_dataset import load_regression_split, one_hot_classes, decode_boxes, compute_iou
from dataset_part2 import load_classification_with_bg


def save_regressor(reg: MyCNNRegressor, path: str | Path) -> None:
    if reg.net is None:
        raise RuntimeError("call fit() before saving MyCNNRegressor.")
    torch.save(
        {
            "state_dict": reg.net.state_dict(),
            "mean": reg.mean,
            "std": reg.std,
            "lr": reg.lr,
            "num_classes": 7
        },
        path
    )


def load_regressor(path: str | Path) -> MyCNNRegressor:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    reg = MyCNNRegressor(lr=ckpt.get("lr", 1e-4))
    reg.mean = ckpt["mean"]
    reg.std = ckpt["std"]
    reg.net = CNNRegNet(num_classes=ckpt.get("num_classes", 7)).to(reg.device)
    reg.net.load_state_dict(ckpt["state_dict"])
    reg.net.eval()
    return reg


def main():
    parser = argparse.ArgumentParser(description="train part 2 CNN detector + regressor on HSLVision")
    parser.add_argument("--max_train_imgs", type=int, default=None, help="limits train images (none = all the dataset)")
    parser.add_argument("--max_val_imgs", type=int, default=500, help="validation images for the verification")
    parser.add_argument("--cls_epochs", type=int, default=15)
    parser.add_argument("--reg_epochs", type=int, default=20)
    parser.add_argument("--debug", action="store_true", help="fast mode for local test")
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    train_limit = 150 if args.debug else args.max_train_imgs
    val_limit = 50 if args.debug else args.max_val_imgs

    # training MyCNN at 8 classes (0 = background, 1..7 = objects)
    print("=== 1. Training MyCNN (8 classes) ===")
    X_cls_tr, y_cls_tr = load_classification_with_bg(
        split_name="train", max_samples=train_limit, bg_per_image=3, streaming=True
    )
    X_cls_va, y_cls_va = load_classification_with_bg(
        split_name="validation", max_samples=val_limit, bg_per_image=3, streaming=True
    )

    cnn_cls = MyCNN(epochs=args.cls_epochs, batch_size=128, lr=1e-3, class_weight="balanced")
    cnn_cls.fit(X_cls_tr, y_cls_tr)

    val_preds_cls = cnn_cls.predict(X_cls_va)
    val_acc = float((val_preds_cls == y_cls_va).mean())
    print(f"[MyCNN 8-class] Validation Accuracy (with background): {val_acc:.4f}")

    cls_ckpt_path = results_dir / "part2_cnn_cls.pth"
    cnn_cls.save(cls_ckpt_path)
    print(f"saved classificator checkpoint in: {cls_ckpt_path}")

    # training MyCNNRegressor (lr=1e-4, Smooth L1 + IoU Loss)
    print("\n=== 2. Training MyCNNRegressor ===")
    X_p_tr, c_tr, Y_tr, _, _ = load_regression_split(
        split="train", samples_per_box=1 if args.debug else 2, debug=args.debug
    )
    X_p_va, c_va, _, crop_va, gt_va = load_regression_split(
        split="validation", samples_per_box=1, debug=args.debug
    )

    # classes in HSLVision are 1..7 -> 0..6 for one_hot_classes(..., num_classes=7)
    C_tr_oh = one_hot_classes(c_tr - 1, num_classes=7)
    C_va_oh = one_hot_classes(c_va - 1, num_classes=7)

    cnn_reg = MyCNNRegressor(lr=1e-4, epochs=args.reg_epochs, batch_size=128)
    cnn_reg.fit(
        X_p_tr, C_tr_oh, Y_tr,
        X_val_patches=X_p_va,
        X_val_cls=C_va_oh,
        val_crop_boxes=crop_va,
        val_gt_boxes=gt_va
    )

    final_val_boxes = decode_boxes(cnn_reg.predict(X_p_va, C_va_oh), crop_va)
    final_val_miou = float(compute_iou(final_val_boxes, gt_va).mean())
    print(f"[MyCNNReg] Final Validation mIoU: {final_val_miou:.4f}")

    reg_ckpt_path = results_dir / "part2_cnn_reg.pth"
    save_regressor(cnn_reg, reg_ckpt_path)
    print(f"saved regressor checkpoint in: {reg_ckpt_path}")


if __name__ == "__main__":
    main()