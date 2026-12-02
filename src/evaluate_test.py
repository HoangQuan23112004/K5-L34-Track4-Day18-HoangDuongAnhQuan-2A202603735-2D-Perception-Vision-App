"""Đánh giá ĐỘC LẬP 1 LẦN DUY NHẤT trên tập TEST với mô hình và ngưỡng đã chốt trên VAL.

Xuất:
  - docs/test-metrics.txt (log số liệu test, khớp mẫu verify.py)
  - docs/errors/error_*.jpg (ảnh so sánh Ground Truth vs Prediction của các lỗi thật)
  - docs/errors/errors_summary.json (mô tả chi tiết từng lỗi để viết Mục 4 REPORT.md)

Chạy từ gốc repo:
    python src/evaluate_test.py --weights models/final.pt --conf-file models/conf.txt --data data/ppe_data.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from tune_threshold import (
    IMG_EXTS,
    box_iou_matrix,
    f_beta,
    is_violation_class,
    label_path_for,
    load_gt_boxes,
    match_detections,
)


def draw_boxes(
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    names: dict[int, str],
    confs: np.ndarray | None = None,
    title: str = "",
) -> np.ndarray:
    canvas = image_bgr.copy()
    for idx in range(len(boxes)):
        x1, y1, x2, y2 = map(int, boxes[idx])
        cname = names.get(int(classes[idx]), str(classes[idx]))
        color = (0, 0, 230) if is_violation_class(cname) else (40, 180, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{cname} {confs[idx]:.2f}" if confs is not None else cname
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(canvas, label, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (25, 25, 25), -1)
        cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return canvas


def inspect_image_errors(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    names: dict[int, str],
    iou_thr: float = 0.5,
) -> dict:
    order = np.argsort(-pred_conf) if len(pred_conf) else np.array([], dtype=int)
    pb = pred_boxes[order] if len(order) else pred_boxes
    pc = pred_cls[order] if len(order) else pred_cls
    pf = pred_conf[order] if len(order) else pred_conf

    iou_mat = box_iou_matrix(pb, gt_boxes)
    matched_gt: set[int] = set()
    fp_list: list[str] = []

    for pi in range(len(pb)):
        best_iou = iou_thr
        best_gi = -1
        for gi in range(len(gt_boxes)):
            if gi in matched_gt or pc[pi] != gt_cls[gi]:
                continue
            if iou_mat[pi, gi] >= best_iou:
                best_iou = float(iou_mat[pi, gi])
                best_gi = gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
        else:
            fp_list.append(f"{names.get(int(pc[pi]), str(pc[pi]))} ({pf[pi]:.2f})")

    fn_list = [names.get(int(gt_cls[gi]), str(gt_cls[gi])) for gi in range(len(gt_boxes)) if gi not in matched_gt]
    viol_fn = [c for c in fn_list if is_violation_class(c)]
    viol_fp = [c for c in fp_list if is_violation_class(c.split()[0])]
    return {
        "fn_count": len(fn_list),
        "fp_count": len(fp_list),
        "violation_fn_count": len(viol_fn),
        "violation_fp_count": len(viol_fp),
        "fn_classes": fn_list,
        "fp_classes": fp_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá 1 lần trên tập TEST và xuất ảnh lỗi.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--conf-file", type=Path, default=Path("models/conf.txt"))
    parser.add_argument("--data", type=Path, default=Path("data/ppe_data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-errors", type=int, default=6)
    parser.add_argument("--metrics-out", type=Path, default=Path("docs/test-metrics.txt"))
    parser.add_argument("--errors-dir", type=Path, default=Path("docs/errors"))
    args = parser.parse_args()

    from ultralytics import YOLO

    conf_thr = float(args.conf_file.read_text(encoding="utf-8").strip())
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    test_dir = root / cfg["test"]
    test_imgs = sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not test_imgs:
        raise FileNotFoundError(f"Không tìm thấy ảnh test trong {test_dir}")

    model = YOLO(str(args.weights))
    names = {int(k): v for k, v in model.names.items()}
    viol_ids = {cid for cid, cname in names.items() if is_violation_class(cname)}

    # 1. Đo chuẩn Ultralytics trên split='test'
    val_res = model.val(data=str(args.data), split="test", imgsz=args.imgsz, conf=conf_thr, verbose=False)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    yolo_p = float(val_res.box.mp)
    yolo_r = float(val_res.box.mr)

    # 2. Đo chi tiết nhóm vi phạm an toàn & trích xuất ảnh lỗi thật trên test
    all_tp = all_fp = all_fn = 0
    v_tp = v_fp = v_fn = 0
    img_tp = img_fp = img_fn = img_tn = 0
    error_candidates = []

    for img_path in test_imgs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt_b, gt_c = load_gt_boxes(label_path_for(img_path), w, h)
        res = model.predict(str(img_path), imgsz=args.imgsz, conf=conf_thr, iou=0.7, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pc = res.boxes.cls.cpu().numpy().astype(np.int32)
            pf = res.boxes.conf.cpu().numpy().astype(np.float32)
        else:
            pb = np.zeros((0, 4), dtype=np.float32)
            pc = np.zeros((0,), dtype=np.int32)
            pf = np.zeros((0,), dtype=np.float32)

        tp, fp, fn = match_detections(gt_b, gt_c, pb, pc, pf, iou_thr=args.iou)
        all_tp += tp
        all_fp += fp
        all_fn += fn

        gt_vm = np.isin(gt_c, list(viol_ids))
        pr_vm = np.isin(pc, list(viol_ids))
        vtp, vfp, vfn = match_detections(gt_b[gt_vm], gt_c[gt_vm], pb[pr_vm], pc[pr_vm], pf[pr_vm], iou_thr=args.iou)
        v_tp += vtp
        v_fp += vfp
        v_fn += vfn

        # Đánh giá mức ảnh: ảnh có vi phạm an toàn hay không
        has_gt_viol = bool(gt_vm.any())
        has_pr_viol = bool(pr_vm.any())
        if has_gt_viol and has_pr_viol:
            img_tp += 1
        elif not has_gt_viol and has_pr_viol:
            img_fp += 1
        elif has_gt_viol and not has_pr_viol:
            img_fn += 1
        else:
            img_tn += 1

        err = inspect_image_errors(gt_b, gt_c, pb, pc, pf, names, iou_thr=args.iou)
        if err["fn_count"] > 0 or err["fp_count"] > 0:
            priority = (err["violation_fn_count"] * 3 + err["violation_fp_count"] * 2 + err["fn_count"] + err["fp_count"])
            error_candidates.append((priority, img_path, gt_b, gt_c, pb, pc, pf, err))

    v_p = v_tp / (v_tp + v_fp) if (v_tp + v_fp) else 0.0
    v_r = v_tp / (v_tp + v_fn) if (v_tp + v_fn) else 0.0
    v_f1 = f_beta(v_p, v_r, beta=1.0)
    v_f2 = f_beta(v_p, v_r, beta=2.0)

    img_p = img_tp / (img_tp + img_fp) if (img_tp + img_fp) else 0.0
    img_r = img_tp / (img_tp + img_fn) if (img_tp + img_fn) else 0.0

    # Lưu tối đa max_errors ảnh lỗi tiêu biểu
    args.errors_dir.mkdir(parents=True, exist_ok=True)
    error_candidates.sort(key=lambda x: x[0], reverse=True)
    saved_errors = []
    for i, (_, img_path, gt_b, gt_c, pb, pc, pf, err) in enumerate(error_candidates[: args.max_errors], start=1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        left = draw_boxes(bgr, gt_b, gt_c, names, confs=None, title=f"Ground Truth: {img_path.name}")
        right = draw_boxes(bgr, pb, pc, names, confs=pf, title=f"Prediction (conf>={conf_thr:.2f})")
        combined = np.hstack([left, right])
        out_img = args.errors_dir / f"error_{i}.jpg"
        cv2.imwrite(str(out_img), combined)
        saved_errors.append(
            {
                "file": out_img.as_posix(),
                "source_image": img_path.name,
                **err,
            }
        )

    (args.errors_dir / "errors_summary.json").write_text(
        json.dumps(saved_errors, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_lines = [
        "=== KET QUA DANH GIA TAP TEST (HELD-OUT) ===",
        f"Weights      : {args.weights.as_posix()}",
        f"Data YAML    : {args.data.as_posix()}",
        f"So anh test  : {len(test_imgs)}",
        f"Nguong conf  : {conf_thr:.2f} (chot tren tap val)",
        "",
        f"Ket qua test: mAP50 = {map50:.4f}",
        f"mAP50-95 (All classes)       : {map50_95:.4f}",
        f"Precision (YOLO val, All)    : {yolo_p:.4f}",
        f"Recall (YOLO val, All)       : {yolo_r:.4f}",
        "",
        "--- Nhom vi pham an toan (no_helmet, no_vest, ...) @ IoU=0.50 ---",
        f"Violation Precision          : {v_p:.4f} (TP={v_tp}, FP={v_fp})",
        f"Violation Recall             : {v_r:.4f} (TP={v_tp}, FN={v_fn})",
        f"Violation F1                 : {v_f1:.4f}",
        f"Violation F2                 : {v_f2:.4f}",
        "",
        "--- Muc anh (Anh co canh bao vi pham hay khong) ---",
        f"Image-level Violation Recall : {img_r:.4f} (TP={img_tp}, FN={img_fn})",
        f"Image-level Violation Prec   : {img_p:.4f} (TP={img_tp}, FP={img_fp}, TN={img_tn})",
        "",
        f"So anh co loi tren test      : {len(error_candidates)} / {len(test_imgs)}",
        f"Anh loi da luu               : {len(saved_errors)} anh tai {args.errors_dir.as_posix()}",
    ]
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
