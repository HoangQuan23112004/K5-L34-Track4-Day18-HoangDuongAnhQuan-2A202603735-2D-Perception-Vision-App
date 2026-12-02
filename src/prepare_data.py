"""Tải và chuẩn hóa chia tập train/val/test cho bộ dữ liệu Ultralytics Construction-PPE.

Chạy từ gốc repo:
    python src/prepare_data.py
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def label_path_for(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def source_group_key(img_path: Path) -> str:
    """Gom các ảnh có cùng tiền tố nguồn (ví dụ cùng video/buổi chụp) vào chung nhóm."""
    stem = img_path.stem
    # Bỏ hậu tố kiểu _frame001, -001, _jpg.rf.<hash>
    cleaned = re.sub(r"_jpg\.rf\.[0-9a-f]+$", "", stem, flags=re.I)
    cleaned = re.sub(r"(?:_frame|_img|[-_])\d+$", "", cleaned, flags=re.I)
    return cleaned or stem


def count_split_stats(images: list[Path], names: dict[int, str]) -> dict:
    class_counts: Counter[str] = Counter()
    total_boxes = 0
    empty_images = 0
    for img in images:
        lbl = label_path_for(img)
        if not lbl.exists():
            empty_images += 1
            continue
        lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_images += 1
            continue
        for ln in lines:
            cls_id = int(ln.split()[0])
            class_counts[names.get(cls_id, str(cls_id))] += 1
            total_boxes += 1
    return {
        "num_images": len(images),
        "num_boxes": total_boxes,
        "empty_images": empty_images,
        "class_counts": dict(sorted(class_counts.items())),
    }


def copy_split(images: list[Path], dst_img_dir: Path, dst_lbl_dir: Path) -> None:
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        shutil.copy2(img, dst_img_dir / img.name)
        lbl = label_path_for(img)
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl_dir / lbl.name)
        else:
            (dst_lbl_dir / f"{img.stem}.txt").write_text("", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset Construction-PPE với split train/val/test sạch.")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định nếu cần tách test từ val.")
    parser.add_argument("--out-yaml", type=Path, default=Path("data/ppe_data.yaml"))
    parser.add_argument("--summary-json", type=Path, default=Path("docs/dataset-summary.json"))
    args = parser.parse_args()

    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("construction-ppe.yaml")
    dataset_root = Path(info["path"]).resolve()
    names = info["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    else:
        names = {int(k): v for k, v in names.items()}

    train_dir = Path(info["train"]).resolve()
    val_dir = Path(info["val"]).resolve()
    raw_test = info.get("test")
    test_dir = Path(raw_test).resolve() if raw_test else None

    train_imgs = list_images(train_dir)
    val_imgs = list_images(val_dir)
    test_imgs = list_images(test_dir) if (test_dir and test_dir.exists() and test_dir != val_dir) else []

    split_mode = "native_train_val_test"
    final_root = dataset_root
    final_train = "images/train"
    final_val = "images/val"
    final_test = "images/test"

    if not test_imgs:
        # Nếu bộ gốc chỉ có train/val, tách cố định 50% của val (theo nhóm nguồn) thành test riêng biệt
        split_mode = f"val_grouped_split_seed_{args.seed}"
        groups: dict[str, list[Path]] = defaultdict(list)
        for img in val_imgs:
            groups[source_group_key(img)].append(img)

        group_keys = sorted(groups.keys())
        rng = random.Random(args.seed)
        rng.shuffle(group_keys)

        new_val: list[Path] = []
        new_test: list[Path] = []
        target_test = max(1, len(val_imgs) // 2)
        for key in group_keys:
            if len(new_test) < target_test:
                new_test.extend(groups[key])
            else:
                new_val.extend(groups[key])

        custom_root = Path("datasets/construction_ppe_prepared").resolve()
        if custom_root.exists():
            shutil.rmtree(custom_root)
        copy_split(train_imgs, custom_root / "images/train", custom_root / "labels/train")
        copy_split(new_val, custom_root / "images/val", custom_root / "labels/val")
        copy_split(new_test, custom_root / "images/test", custom_root / "labels/test")

        final_root = custom_root
        val_imgs = list_images(custom_root / "images/val")
        test_imgs = list_images(custom_root / "images/test")
    else:
        final_train = str(train_dir.relative_to(dataset_root).as_posix())
        final_val = str(val_dir.relative_to(dataset_root).as_posix())
        final_test = str(test_dir.relative_to(dataset_root).as_posix())

    yaml_data = {
        "path": str(final_root.as_posix()),
        "train": final_train,
        "val": final_val,
        "test": final_test,
        "names": names,
    }
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.write_text(yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    summary = {
        "source": "Ultralytics Construction-PPE (https://docs.ultralytics.com/datasets/detect/construction-ppe/)",
        "license": "AGPL-3.0 (Ultralytics dataset distribution)",
        "split_mode": split_mode,
        "seed": args.seed,
        "data_yaml": str(args.out_yaml.as_posix()),
        "num_classes": len(names),
        "names": names,
        "splits": {
            "train": count_split_stats(train_imgs, names),
            "val": count_split_stats(val_imgs, names),
            "test": count_split_stats(test_imgs, names),
        },
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Đã chuẩn bị dataset ({split_mode})")
    print(f"     YAML   : {args.out_yaml}")
    print(f"     Summary: {args.summary_json}")
    for sp in ("train", "val", "test"):
        st = summary["splits"][sp]
        print(f"     {sp:5s}  : {st['num_images']} ảnh | {st['num_boxes']} boxes")


if __name__ == "__main__":
    main()
