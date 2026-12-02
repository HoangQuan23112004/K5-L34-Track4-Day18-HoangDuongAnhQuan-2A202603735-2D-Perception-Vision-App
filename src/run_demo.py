"""Chạy suy luận CLI nhanh và tạo ảnh demo vào docs/demo/.

Chạy từ gốc repo:
    python src/run_demo.py --weights models/final.pt --conf-file models/conf.txt --source <anh_hoac_thu_muc>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml

from ppe_logic import analyze_detections, annotate_frame, extract_detections
from tune_threshold import IMG_EXTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy CLI SafeSite PPE Guard và xuất ảnh demo.")
    parser.add_argument("--weights", type=Path, default=Path("models/final.pt"))
    parser.add_argument("--conf-file", type=Path, default=Path("models/conf.txt"))
    parser.add_argument("--source", type=Path, default=None, help="Ảnh hoặc thư mục ảnh. Bỏ trống sẽ lấy mẫu từ test.")
    parser.add_argument("--data", type=Path, default=Path("data/ppe_data.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/demo"))
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    from ultralytics import YOLO

    conf_thr = float(args.conf_file.read_text(encoding="utf-8").strip()) if args.conf_file.exists() else 0.30
    if args.source is not None:
        if args.source.is_dir():
            imgs = sorted(p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        else:
            imgs = [args.source]
    else:
        cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
        test_dir = Path(cfg["path"]) / cfg["test"]
        imgs = sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)

    model = YOLO(str(args.weights))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for img_path in imgs:
        if saved >= args.limit:
            break
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        res = model.predict(bgr, imgsz=640, conf=conf_thr, verbose=False)[0]
        dets = extract_detections(res)
        summary = analyze_detections(dets)
        annotated = annotate_frame(bgr, dets, summary)
        out_path = args.out_dir / f"demo_{saved + 1}.jpg"
        cv2.imwrite(str(out_path), annotated)
        print(
            f"[DEMO] {out_path.as_posix()} | {img_path.name} -> "
            f"{summary.status} (Score={summary.score}%, Violations={summary.total_violations})"
        )
        saved += 1


if __name__ == "__main__":
    main()
