"""merge_datasets.py — 把多個 Roboflow 資料集合併到 data/raw/

職責:
1. 掃描來源資料夾 (tempdata/) 下的每個 Roboflow 資料集
2. 讀取每個資料集的 data.yaml, 建立「原始類別 → 我們的 6 標準類別」的映射
3. 走訪所有 train/valid/test 子集 (我們的 DatasetPreparer 會自行重切, 此處全部收進來)
4. 影像複製 (前綴避免衝突) + 標註 .txt 重寫 (使用我們的標準 class ID)
5. 統計每個資料集的對應情況, 印出報告

我們的標準 6 類別:
    0=Train, 1=Person, 2=Motorcycle, 3=Car, 4=Truck (含公車), 5=Bicycle

用法:
    # 預覽模式 (不複製檔案, 只印映射統計)
    python scripts/merge_datasets.py --dry-run

    # 實際合併
    python scripts/merge_datasets.py

    # 自訂來源/目的
    python scripts/merge_datasets.py --source ../tempdata --dest data/raw

    # 合併前清空 data/raw/
    python scripts/merge_datasets.py --clear-dest
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml


# 我們的標準類別 (對齊 src/dataset_preparer.py 的 CLASS_NAMES)
OUR_CLASS_NAMES = ["Train", "Person", "Motorcycle", "Car", "Truck", "Bicycle"]

# 各 Roboflow 資料集的命名別名 → 我們的標準 ID
NAME_TO_OUR_ID: dict[str, int] = {
    # Train
    "train": 0,
    # Person
    "person": 1,
    "pedestrian": 1,
    "human": 1,
    "people": 1,
    # Motorcycle
    "motorcycle": 2,
    "motorbike": 2,
    "scooter": 2,
    # Car
    "car": 3,
    "cars": 3,
    # Truck (含公車與其各種尺寸別名 — 使用者已確認 bus → Truck)
    "truck": 4,
    "bus": 4,
    "big bus": 4,
    "big truck": 4,
    "bus-l-": 4,
    "bus-s-": 4,
    "mid truck": 4,
    "small bus": 4,
    "small truck": 4,
    "truck-l-": 4,
    "truck-m-": 4,
    "truck-s-": 4,
    "truck-xl-": 4,
    # Bicycle (cyclist 含人+腳踏車, 保守對齊到 Bicycle)
    "bicycle": 5,
    "bike": 5,
    "cyclist": 5,
}

VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def map_name(name: str) -> int | None:
    """把資料集裡的類別名 (任意大小寫) 映射到我們的 6 類 ID, 不可用則回 None."""
    return NAME_TO_OUR_ID.get(name.strip().lower())


def slugify_prefix(folder_name: str) -> str:
    """從 Roboflow 資料夾名稱產生短前綴.

    範例: "Taiwan Street Crossing.v3-extra-own-photos.yolov8" -> "twstreet"
    """
    # 移除常見的 Roboflow 後綴模式
    name = re.sub(r"\.v\d+.*$", "", folder_name)
    # 移除空白、底線, 全小寫
    name = re.sub(r"[\s_\-]+", "", name).lower()
    # 保留前 12 字
    return name[:12] if name else "ds"


def build_remap_table(
    data_yaml_path: Path,
) -> tuple[dict[int, int], dict[int, str], list[str]]:
    """讀取 data.yaml, 建立「原始 class_id → 我們 class_id」表 + 反向命名追蹤.

    Returns:
        remap: 原 class_id -> 我們 class_id (略過的不在表中)
        drop_reasons: 原 class_id -> 原類別名 (僅給統計用)
        names: data.yaml 中的 names 列表 (原始順序)
    """
    raw = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    names: list[str] = raw.get("names", [])
    if isinstance(names, dict):
        # 偶爾 names 會是 {0: 'car', 1: 'bus', ...} 形式
        names = [names[i] for i in sorted(names.keys())]

    remap: dict[int, int] = {}
    drop_reasons: dict[int, str] = {}
    for src_id, src_name in enumerate(names):
        tgt = map_name(src_name)
        if tgt is None:
            drop_reasons[src_id] = src_name
        else:
            remap[src_id] = tgt
    return remap, drop_reasons, names


def collect_image_label_pairs(dataset_root: Path) -> list[tuple[Path, Path]]:
    """從一個 Roboflow 資料集找出所有 (image, label) 配對, 涵蓋 train/valid/test."""
    pairs: list[tuple[Path, Path]] = []
    for split in ("train", "valid", "test"):
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        for ext in VALID_IMAGE_EXTS:
            for img in img_dir.glob(f"*{ext}"):
                lbl = lbl_dir / (img.stem + ".txt")
                if lbl.exists():
                    pairs.append((img, lbl))
    return pairs


def rewrite_label(
    src_label: Path, remap: dict[int, int]
) -> tuple[list[str], dict[int, int]]:
    """重寫單一 .txt 標註, 依 remap 過濾並轉換 class_id.

    Returns:
        new_lines: 新的 YOLO 格式行串列 (可能為空)
        per_class_count: 該標註檔對 *我們* 各類別的計數
    """
    new_lines: list[str] = []
    per_class_count: dict[int, int] = defaultdict(int)
    for line in src_label.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
            coords = [float(p) for p in parts[1:]]
        except ValueError:
            continue
        if cid not in remap:
            continue  # 不在我們關注的類別, 丟棄這個 bbox
        new_cid = remap[cid]
        new_lines.append(
            f"{new_cid} {coords[0]:.6f} {coords[1]:.6f} {coords[2]:.6f} {coords[3]:.6f}"
        )
        per_class_count[new_cid] += 1
    return new_lines, per_class_count


def process_dataset(
    dataset_dir: Path,
    dest_dir: Path,
    dry_run: bool,
) -> dict:
    """處理單一資料集, 回傳統計 dict."""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return {"error": f"missing data.yaml at {dataset_dir}"}

    remap, drop_reasons, names = build_remap_table(yaml_path)
    prefix = slugify_prefix(dataset_dir.name)
    pairs = collect_image_label_pairs(dataset_dir)

    stats = {
        "dataset": dataset_dir.name,
        "prefix": prefix,
        "source_classes": names,
        "kept_classes": {src_id: OUR_CLASS_NAMES[remap[src_id]] for src_id in remap},
        "dropped_classes": drop_reasons,
        "total_pairs": len(pairs),
        "copied_pairs": 0,
        "skipped_no_target_box": 0,
        "per_class_box_count": defaultdict(int),
    }

    for img_src, lbl_src in pairs:
        new_lines, per_cls = rewrite_label(lbl_src, remap)
        if not new_lines:
            stats["skipped_no_target_box"] += 1
            continue
        for cls_id, cnt in per_cls.items():
            stats["per_class_box_count"][cls_id] += cnt
        stats["copied_pairs"] += 1

        if dry_run:
            continue

        # 命名: <prefix>_<原檔名>.<ext>
        new_stem = f"{prefix}_{img_src.stem}"
        new_img_path = dest_dir / (new_stem + img_src.suffix.lower())
        new_lbl_path = dest_dir / (new_stem + ".txt")
        shutil.copy2(img_src, new_img_path)
        new_lbl_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    return stats


def print_dataset_report(stats: dict) -> None:
    print(f"\n--- {stats['dataset']}  (prefix: {stats['prefix']}_)")
    if "error" in stats:
        print(f"  ERROR: {stats['error']}")
        return
    print(f"  source classes ({len(stats['source_classes'])}): {stats['source_classes']}")
    print(f"  kept   : {stats['kept_classes']}")
    print(f"  dropped: {stats['dropped_classes']}")
    print(
        f"  pairs  : total={stats['total_pairs']}, "
        f"will_copy={stats['copied_pairs']}, "
        f"skipped_empty_after_remap={stats['skipped_no_target_box']}"
    )
    print("  per-class boxes after remap:")
    for cls_id, name in enumerate(OUR_CLASS_NAMES):
        cnt = stats["per_class_box_count"].get(cls_id, 0)
        marker = "" if cnt > 0 else "  (none)"
        print(f"    {cls_id} {name:12s}: {cnt}{marker}")


def print_grand_total(all_stats: list[dict]) -> None:
    grand = defaultdict(int)
    total_imgs = 0
    for s in all_stats:
        if "error" in s:
            continue
        total_imgs += s["copied_pairs"]
        for cls_id, cnt in s["per_class_box_count"].items():
            grand[cls_id] += cnt
    print("\n========================================")
    print(f"GRAND TOTAL ({len(all_stats)} datasets)")
    print(f"  Total image+label pairs to write: {total_imgs}")
    print("  Total boxes per class:")
    for cls_id, name in enumerate(OUR_CLASS_NAMES):
        cnt = grand[cls_id]
        warn = "  <-- WARNING: 0 samples!" if cnt == 0 and name != "Train" else ""
        print(f"    {cls_id} {name:12s}: {cnt}{warn}")
    print()
    if grand[0] == 0:
        print(
            "Note: Train class is 0 - this is expected since you will provide Taiwan "
            "CCTV manual labels for Train class separately (see Path B strategy)."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge multiple Roboflow YOLOv8 datasets into data/raw/")
    parser.add_argument("--source", type=Path, default=Path("../tempdata"))
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument("--dry-run", action="store_true", help="不複製檔案, 只印映射統計")
    parser.add_argument("--clear-dest", action="store_true", help="合併前清空 dest 資料夾")
    args = parser.parse_args()

    # 將相對路徑相對於專案根目錄解析 (scripts/ 的上一層)
    project_root = Path(__file__).parent.parent.resolve()
    source = (project_root / args.source).resolve() if not args.source.is_absolute() else args.source
    dest = (project_root / args.dest).resolve() if not args.dest.is_absolute() else args.dest

    if not source.exists():
        print(f"ERROR: source directory not found: {source}", file=sys.stderr)
        return 2

    dataset_dirs = sorted(p for p in source.iterdir() if p.is_dir() and (p / "data.yaml").exists())
    if not dataset_dirs:
        print(f"ERROR: no Roboflow datasets (with data.yaml) under {source}", file=sys.stderr)
        return 2

    print(f"Source: {source}")
    print(f"Dest  : {dest}")
    print(f"Mode  : {'DRY-RUN (no files written)' if args.dry_run else 'EXECUTE'}")
    print(f"Found {len(dataset_dirs)} datasets:")
    for d in dataset_dirs:
        print(f"  - {d.name}")

    if not args.dry_run:
        if args.clear_dest and dest.exists():
            print(f"\nClearing {dest} ...")
            for item in dest.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
        dest.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for ds in dataset_dirs:
        stats = process_dataset(ds, dest, dry_run=args.dry_run)
        print_dataset_report(stats)
        all_stats.append(stats)

    print_grand_total(all_stats)

    if args.dry_run:
        print("Dry-run complete. Re-run without --dry-run to actually copy files.")
    else:
        print(f"Done. {dest} populated with merged data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
