"""Quét ngưỡng confidence trên tập VAL để chọn ngưỡng tối ưu cho bài toán an toàn PPE.

TUYỆT ĐỐI chỉ dùng tập val (không chạm tập test).
Tối ưu F2-score trên nhóm vi phạm an toàn (no_helmet, no_vest, ...) vì bỏ sót vi phạm
nguy hiểm hơn báo nhầm.

Chạy từ gốc repo:
    python src/tune_threshold.py --weights models/final.pt --data data/ppe_data.yaml
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_violation_class(name: str) -> bool:
    low = name.lower().replace("-", "_")
    return low.startswith("no_") or "missing" in low or "without" in low


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU giữa 2 tập box định dạng xyxy."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0], 0, None) * np.clip(boxes1[:, 3] - boxes1[:, 1], 0, None)
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0], 0, None) * np.clip(boxes2[:, 3] - boxes2[:, 1], 0, None)
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    return inter / union


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    if not lbl_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    boxes, classes = [], []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - w / 2) * img_w
        y1 = (yc - h / 2) * img_h
        x2 = (xc + w / 2) * img_w
        y2 = (yc + h / 2) * img_h
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_id)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int32)


def label_path_for(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def match_detections(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    iou_thr: float = 0.5,
) -> tuple[int, int, int]:
    """Khớp tham lam theo confidence giảm dần cùng class. Trả về (tp, fp, fn)."""
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    order = np.argsort(-pred_conf)
    pred_boxes = pred_boxes[order]
    pred_cls = pred_cls[order]

    iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
    matched_gt = set()
    tp = 0
    for pi in range(len(pred_boxes)):
        best_iou = iou_thr
        best_gi = -1
        for gi in range(len(gt_boxes)):
            if gi in matched_gt or pred_cls[pi] != gt_cls[gi]:
                continue
            if iou_mat[pi, gi] >= best_iou:
                best_iou = float(iou_mat[pi, gi])
                best_gi = gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            tp += 1
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def f_beta(precision: float, recall: float, beta: float = 2.0) -> float:
    denom = (beta**2) * precision + recall
    if denom == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="Chọn ngưỡng confidence trên tập VAL.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/ppe_data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--conf-out", type=Path, default=Path("models/conf.txt"))
    parser.add_argument("--csv-out", type=Path, default=Path("docs/val-threshold-sweep.csv"))
    args = parser.parse_args()

    from PIL import Image
    from ultralytics import YOLO

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    val_dir = root / cfg["val"]
    val_imgs = sorted(p for p in val_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not val_imgs:
        raise FileNotFoundError(f"Không tìm thấy ảnh val trong {val_dir}")

    model = YOLO(str(args.weights))
    names = {int(k): v for k, v in model.names.items()}
    viol_ids = {cid for cid, cname in names.items() if is_violation_class(cname)}

    # Suy luận một lượt ở ngưỡng thấp nhất (0.05) rồi lọc lại cho từng ngưỡng để nhanh & nhất quán
    cached = []
    for img_path in val_imgs:
        with Image.open(img_path) as im:
            w, h = im.size
        gt_b, gt_c = load_gt_boxes(label_path_for(img_path), w, h)
        res = model.predict(str(img_path), imgsz=args.imgsz, conf=0.05, iou=0.7, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pc = res.boxes.cls.cpu().numpy().astype(np.int32)
            pf = res.boxes.conf.cpu().numpy().astype(np.float32)
        else:
            pb = np.zeros((0, 4), dtype=np.float32)
            pc = np.zeros((0,), dtype=np.int32)
            pf = np.zeros((0,), dtype=np.float32)
        cached.append((gt_b, gt_c, pb, pc, pf))

    thresholds = [round(x, 2) for x in np.arange(0.15, 0.71, 0.05)]
    rows = []
    best_row = None

    for thr in thresholds:
        all_tp = all_fp = all_fn = 0
        v_tp = v_fp = v_fn = 0

        for gt_b, gt_c, pb, pc, pf in cached:
            keep = pf >= thr
            pb_t, pc_t, pf_t = pb[keep], pc[keep], pf[keep]

            tp, fp, fn = match_detections(gt_b, gt_c, pb_t, pc_t, pf_t, iou_thr=args.iou)
            all_tp += tp
            all_fp += fp
            all_fn += fn

            if viol_ids:
                gt_vm = np.isin(gt_c, list(viol_ids))
                pr_vm = np.isin(pc_t, list(viol_ids))
                vtp, vfp, vfn = match_detections(
                    gt_b[gt_vm], gt_c[gt_vm], pb_t[pr_vm], pc_t[pr_vm], pf_t[pr_vm], iou_thr=args.iou
                )
                v_tp += vtp
                v_fp += vfp
                v_fn += vfn

        all_p = all_tp / (all_tp + all_fp) if (all_tp + all_fp) else 0.0
        all_r = all_tp / (all_tp + all_fn) if (all_tp + all_fn) else 0.0
        all_f1 = f_beta(all_p, all_r, beta=1.0)

        v_p = v_tp / (v_tp + v_fp) if (v_tp + v_fp) else 0.0
        v_r = v_tp / (v_tp + v_fn) if (v_tp + v_fn) else 0.0
        v_f1 = f_beta(v_p, v_r, beta=1.0)
        v_f2 = f_beta(v_p, v_r, beta=2.0)

        row = {
            "conf": thr,
            "all_precision": round(all_p, 4),
            "all_recall": round(all_r, 4),
            "all_f1": round(all_f1, 4),
            "violation_precision": round(v_p, 4),
            "violation_recall": round(v_r, 4),
            "violation_f1": round(v_f1, 4),
            "violation_f2": round(v_f2, 4),
        }
        rows.append(row)
        # Ưu tiên F2 trên nhóm vi phạm an toàn (cần Recall cao mà Precision không quá thấp)
        score_key = (row["violation_f2"], row["all_f1"])
        if best_row is None or score_key > (best_row["violation_f2"], best_row["all_f1"]):
            best_row = row

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    assert best_row is not None
    args.conf_out.parent.mkdir(parents=True, exist_ok=True)
    args.conf_out.write_text(f"{best_row['conf']:.2f}\n", encoding="utf-8")

    print(f"[OK] Đã quét {len(thresholds)} ngưỡng trên {len(val_imgs)} ảnh VAL.")
    print(f"     Ngưỡng chọn : {best_row['conf']:.2f} (lưu tại {args.conf_out})")
    print(
        f"     VAL Violation: P={best_row['violation_precision']:.3f}, "
        f"R={best_row['violation_recall']:.3f}, F2={best_row['violation_f2']:.3f}"
    )
    print(
        f"     VAL All      : P={best_row['all_precision']:.3f}, "
        f"R={best_row['all_recall']:.3f}, F1={best_row['all_f1']:.3f}"
    )
    print(f"     Bảng chi tiết: {args.csv_out}")


if __name__ == "__main__":
    main()
