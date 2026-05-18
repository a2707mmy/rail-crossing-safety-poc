"""DatasetPreparer - 資料工程模組

職責 (依計畫書 §4.2 與訓練協作手冊 Phase 1):
1. 解析 VOC (XML) / COCO (JSON) / YOLO (.txt) 三種標註格式
2. 統一轉為 YOLO 格式，產生 images/train, labels/train, images/val, labels/val 目錄結構
3. 透過 Albumentations 套用光照/天候/幾何擴增，對抗長尾問題 (夜間、雨天、極端光照)
4. 產生 Ultralytics 訓練用 dataset.yaml

6 標籤類別 (依資料蒐集指南):
    Train, Person, Motorcycle, Car, Truck, Bicycle
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import albumentations as A
import cv2
import numpy as np
import yaml
from tqdm import tqdm


CLASS_NAMES: list[str] = [
    "Train",
    "Person",
    "Motorcycle",
    "Car",
    "Truck",
    "Bicycle",
]
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

VALID_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BoundingBox:
    """歸一化到 [0,1] 的 YOLO 格式 bbox."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def is_valid(self) -> bool:
        return (
            0 <= self.x_center <= 1
            and 0 <= self.y_center <= 1
            and 0 < self.width <= 1
            and 0 < self.height <= 1
        )

    def to_yolo_line(self) -> str:
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )


@dataclass(slots=True)
class Annotation:
    """單張影像的標註資訊."""

    image_path: Path
    image_width: int
    image_height: int
    boxes: list[BoundingBox] = field(default_factory=list)


class DatasetPreparer:
    """資料工程管線 - 從原始資料到 Ultralytics 可訓練格式.

    Args:
        raw_dir: 原始資料夾路徑 (遞迴搜尋影像 + 標註)
        processed_dir: 處理後輸出資料夾 (YOLO 標準結構)
        val_ratio: 驗證集比例 (預設 0.2)
        seed: 切分隨機種子 (確保可重現)
    """

    def __init__(
        self,
        raw_dir: Path | str,
        processed_dir: Path | str,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.raw_dir = Path(raw_dir).resolve()
        self.processed_dir = Path(processed_dir).resolve()
        self.val_ratio = val_ratio
        self.seed = seed

        self.stats: dict[str, int] = {
            "parsed_images": 0,
            "parsed_boxes": 0,
            "skipped_no_image": 0,
            "skipped_invalid_box": 0,
            "skipped_unknown_class": 0,
            "train_count": 0,
            "val_count": 0,
            "augmented_count": 0,
        }

    # ------------------------------------------------------------------ #
    # Phase 1: parse_annotations - 解析多種格式
    # ------------------------------------------------------------------ #

    def parse_annotations(
        self,
        format: Literal["voc", "coco", "yolo", "auto"] = "auto",
    ) -> list[Annotation]:
        """從 raw_dir 解析所有標註.

        format="auto" 會依附檔名數量自動判斷 (.txt → yolo, .xml → voc, .json → coco).
        """
        if format == "auto":
            format = self._detect_format()
            logger.info("Auto-detected annotation format: %s", format)

        if format == "yolo":
            annotations = self._parse_yolo()
        elif format == "voc":
            annotations = self._parse_voc()
        elif format == "coco":
            annotations = self._parse_coco()
        else:
            raise ValueError(f"Unsupported format: {format}")

        # 統計與防呆
        self.stats["parsed_images"] = len(annotations)
        self.stats["parsed_boxes"] = sum(len(a.boxes) for a in annotations)
        logger.info(
            "Parsed %d images with %d total bboxes (skipped: %s)",
            self.stats["parsed_images"],
            self.stats["parsed_boxes"],
            {k: v for k, v in self.stats.items() if k.startswith("skipped")},
        )
        return annotations

    def _detect_format(self) -> Literal["voc", "coco", "yolo"]:
        counts = {
            "yolo": sum(1 for _ in self.raw_dir.rglob("*.txt")),
            "voc": sum(1 for _ in self.raw_dir.rglob("*.xml")),
            "coco": sum(1 for _ in self.raw_dir.rglob("*.json")),
        }
        winner = max(counts, key=counts.get)
        if counts[winner] == 0:
            raise FileNotFoundError(
                f"No annotation files (.txt/.xml/.json) found under {self.raw_dir}"
            )
        return winner  # type: ignore[return-value]

    def _iter_images(self) -> Iterable[Path]:
        for ext in VALID_IMAGE_EXTENSIONS:
            yield from self.raw_dir.rglob(f"*{ext}")

    def _parse_yolo(self) -> list[Annotation]:
        """YOLO 格式: 每張影像對應一個同名 .txt 標註檔."""
        annotations: list[Annotation] = []
        for img_path in self._iter_images():
            label_path = img_path.with_suffix(".txt")
            if not label_path.exists():
                # 嘗試 labels/ 同層目錄
                alt = img_path.parent.parent / "labels" / label_path.name
                if alt.exists():
                    label_path = alt
                else:
                    continue

            wh = self._read_image_size(img_path)
            if wh is None:
                self.stats["skipped_no_image"] += 1
                continue
            w, h = wh

            boxes: list[BoundingBox] = []
            for line_num, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(p) for p in parts[1:])
                except ValueError:
                    logger.warning("Invalid YOLO line %s:%d: %s", label_path, line_num, line)
                    self.stats["skipped_invalid_box"] += 1
                    continue
                if cid >= len(CLASS_NAMES):
                    self.stats["skipped_unknown_class"] += 1
                    continue
                box = BoundingBox(cid, xc, yc, bw, bh)
                if not box.is_valid():
                    self.stats["skipped_invalid_box"] += 1
                    continue
                boxes.append(box)

            annotations.append(Annotation(img_path, w, h, boxes))
        return annotations

    def _parse_voc(self) -> list[Annotation]:
        """Pascal VOC: 每張影像對應同名 .xml."""
        annotations: list[Annotation] = []
        for xml_path in self.raw_dir.rglob("*.xml"):
            try:
                root = ET.parse(xml_path).getroot()
            except ET.ParseError as e:
                logger.warning("Failed to parse %s: %s", xml_path, e)
                continue

            filename_elem = root.find("filename")
            if filename_elem is None or not filename_elem.text:
                continue
            img_path = xml_path.parent / filename_elem.text
            if not img_path.exists():
                self.stats["skipped_no_image"] += 1
                continue

            size = root.find("size")
            if size is None:
                continue
            w = int(size.findtext("width", "0"))
            h = int(size.findtext("height", "0"))
            if w == 0 or h == 0:
                continue

            boxes: list[BoundingBox] = []
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip()
                if name not in CLASS_TO_ID:
                    self.stats["skipped_unknown_class"] += 1
                    continue
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                xmin = float(bnd.findtext("xmin", "0"))
                ymin = float(bnd.findtext("ymin", "0"))
                xmax = float(bnd.findtext("xmax", "0"))
                ymax = float(bnd.findtext("ymax", "0"))
                box = BoundingBox(
                    class_id=CLASS_TO_ID[name],
                    x_center=((xmin + xmax) / 2) / w,
                    y_center=((ymin + ymax) / 2) / h,
                    width=(xmax - xmin) / w,
                    height=(ymax - ymin) / h,
                )
                if not box.is_valid():
                    self.stats["skipped_invalid_box"] += 1
                    continue
                boxes.append(box)

            annotations.append(Annotation(img_path, w, h, boxes))
        return annotations

    def _parse_coco(self) -> list[Annotation]:
        """COCO: 整個資料集集中於單一 .json."""
        annotations: list[Annotation] = []
        for json_path in self.raw_dir.rglob("*.json"):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse %s: %s", json_path, e)
                continue
            if not all(k in data for k in ("images", "annotations", "categories")):
                continue

            cat_map = {c["id"]: c["name"] for c in data["categories"]}
            image_map = {img["id"]: img for img in data["images"]}
            ann_by_image: dict[int, list[dict]] = {}
            for ann in data["annotations"]:
                ann_by_image.setdefault(ann["image_id"], []).append(ann)

            for img_id, img_info in image_map.items():
                img_path = json_path.parent / img_info["file_name"]
                if not img_path.exists():
                    self.stats["skipped_no_image"] += 1
                    continue
                w, h = int(img_info["width"]), int(img_info["height"])
                boxes: list[BoundingBox] = []
                for ann in ann_by_image.get(img_id, []):
                    name = cat_map.get(ann["category_id"], "").strip()
                    if name not in CLASS_TO_ID:
                        self.stats["skipped_unknown_class"] += 1
                        continue
                    x, y, bw, bh = ann["bbox"]
                    box = BoundingBox(
                        class_id=CLASS_TO_ID[name],
                        x_center=(x + bw / 2) / w,
                        y_center=(y + bh / 2) / h,
                        width=bw / w,
                        height=bh / h,
                    )
                    if not box.is_valid():
                        self.stats["skipped_invalid_box"] += 1
                        continue
                    boxes.append(box)
                annotations.append(Annotation(img_path, w, h, boxes))
        return annotations

    @staticmethod
    def _read_image_size(img_path: Path) -> tuple[int, int] | None:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        return w, h

    # ------------------------------------------------------------------ #
    # Phase 1: convert_to_yolo - 切分並輸出 YOLO 結構
    # ------------------------------------------------------------------ #

    def convert_to_yolo(self, annotations: list[Annotation]) -> tuple[Path, Path]:
        """切分 train/val 並寫入 processed_dir 標準結構.

        Returns:
            (images_dir, labels_dir): processed_dir/images, processed_dir/labels
        """
        if not annotations:
            raise ValueError("No annotations to convert")

        # 重新建構乾淨輸出目錄
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (self.processed_dir / sub).mkdir(parents=True, exist_ok=True)

        # 可重現的切分
        rng = random.Random(self.seed)
        shuffled = list(annotations)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * self.val_ratio))
        val_set = set(id(a) for a in shuffled[:n_val])

        for ann in tqdm(annotations, desc="convert_to_yolo"):
            split = "val" if id(ann) in val_set else "train"
            dst_img = self.processed_dir / "images" / split / ann.image_path.name
            dst_lbl = (self.processed_dir / "labels" / split / ann.image_path.stem).with_suffix(".txt")

            # 寫入 (複製) 影像
            if not dst_img.exists():
                shutil.copy2(ann.image_path, dst_img)
            # 寫入標註
            dst_lbl.write_text(
                "\n".join(b.to_yolo_line() for b in ann.boxes) + ("\n" if ann.boxes else ""),
                encoding="utf-8",
            )

            if split == "train":
                self.stats["train_count"] += 1
            else:
                self.stats["val_count"] += 1

        logger.info(
            "Converted to YOLO: train=%d, val=%d",
            self.stats["train_count"],
            self.stats["val_count"],
        )
        return self.processed_dir / "images", self.processed_dir / "labels"

    # ------------------------------------------------------------------ #
    # Phase 1: apply_augmentations - Albumentations 進階擴增
    # ------------------------------------------------------------------ #

    def apply_augmentations(self, multiplier: int = 3) -> None:
        """對 train 集套用擴增，每張影像額外生成 multiplier 個變體.

        擴增策略依計畫書 §3.3:
        - 光照: RandomBrightnessContrast, RandomGamma, RandomSunFlare
        - 天候: GaussNoise, RandomRain, RandomFog
        - 幾何: Affine (微平移與小尺度縮放)

        注意: 不啟用水平翻轉 - 平交道左右非對稱 (行車方向),
        翻轉會破壞語意.
        """
        if multiplier <= 0:
            logger.info("Augmentation skipped (multiplier=0)")
            return

        transform = self._build_augmentation_pipeline()
        img_dir = self.processed_dir / "images" / "train"
        lbl_dir = self.processed_dir / "labels" / "train"

        sources = sorted(p for ext in VALID_IMAGE_EXTENSIONS for p in img_dir.glob(f"*{ext}"))
        for img_path in tqdm(sources, desc="apply_augmentations"):
            lbl_path = (lbl_dir / img_path.stem).with_suffix(".txt")
            if not lbl_path.exists():
                continue

            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                logger.warning("Cannot read image: %s", img_path)
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

            bboxes, class_labels = self._read_yolo_labels(lbl_path)
            if not bboxes:
                continue

            for k in range(multiplier):
                try:
                    out = transform(
                        image=image_rgb,
                        bboxes=bboxes,
                        class_labels=class_labels,
                    )
                except Exception as e:
                    logger.warning("Augmentation failed on %s (run %d): %s", img_path.name, k, e)
                    continue

                if not out["bboxes"]:
                    # 擴增後所有 bbox 都被裁掉了 - 跳過
                    continue

                aug_stem = f"{img_path.stem}_aug{k}"
                aug_img = (img_dir / aug_stem).with_suffix(img_path.suffix)
                aug_lbl = (lbl_dir / aug_stem).with_suffix(".txt")

                cv2.imwrite(str(aug_img), cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR))
                aug_lbl.write_text(
                    "\n".join(
                        f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                        for (x, y, w, h), cls in zip(out["bboxes"], out["class_labels"])
                    )
                    + "\n",
                    encoding="utf-8",
                )
                self.stats["augmented_count"] += 1

        logger.info("Augmentation done: +%d augmented images", self.stats["augmented_count"])

    @staticmethod
    def _build_augmentation_pipeline() -> A.Compose:
        """組合 Albumentations 擴增鏈, 依計畫書 §3.3 要求."""
        return A.Compose(
            [
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(
                            brightness_limit=0.3, contrast_limit=0.3, p=1.0
                        ),
                        A.RandomGamma(gamma_limit=(70, 130), p=1.0),
                    ],
                    p=0.7,
                ),
                # 火車大燈光暈模擬 - 訓練模型忽略光斑
                A.RandomSunFlare(
                    flare_roi=(0, 0, 1, 0.5),
                    src_radius=120,
                    p=0.2,
                ),
                A.OneOf(
                    [
                        A.GaussNoise(p=1.0),
                        A.RandomRain(p=1.0),
                        A.RandomFog(p=1.0),
                    ],
                    p=0.3,
                ),
                # 微平移 + 小尺度縮放, 模擬鏡頭震動與焦距變化
                A.Affine(
                    translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                    scale=(0.9, 1.1),
                    rotate=(-3, 3),
                    p=0.5,
                    fit_output=False,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=0.3,
            ),
        )

    @staticmethod
    def _read_yolo_labels(label_path: Path) -> tuple[list[tuple[float, ...]], list[int]]:
        bboxes: list[tuple[float, ...]] = []
        class_labels: list[int] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
                xc, yc, w, h = (float(p) for p in parts[1:])
            except ValueError:
                continue
            bboxes.append((xc, yc, w, h))
            class_labels.append(cid)
        return bboxes, class_labels

    # ------------------------------------------------------------------ #
    # Phase 1: generate_dataset_yaml - Ultralytics 訓練清單
    # ------------------------------------------------------------------ #

    def generate_dataset_yaml(self, out_path: Path | None = None) -> Path:
        """產生 Ultralytics 訓練用 dataset.yaml.

        若 out_path 未指定, 預設寫入 processed_dir/dataset.yaml.
        """
        out_path = Path(out_path) if out_path else self.processed_dir / "dataset.yaml"
        spec = {
            "path": str(self.processed_dir),
            "train": "images/train",
            "val": "images/val",
            "nc": len(CLASS_NAMES),
            "names": {i: name for i, name in enumerate(CLASS_NAMES)},
        }
        out_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        logger.info("Wrote dataset.yaml -> %s", out_path)
        return out_path

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def report(self) -> str:
        """回傳人類可讀的統計摘要."""
        return (
            f"DatasetPreparer stats:\n"
            f"  parsed images        : {self.stats['parsed_images']}\n"
            f"  parsed boxes         : {self.stats['parsed_boxes']}\n"
            f"  skipped (no image)   : {self.stats['skipped_no_image']}\n"
            f"  skipped (invalid box): {self.stats['skipped_invalid_box']}\n"
            f"  skipped (unknown cls): {self.stats['skipped_unknown_class']}\n"
            f"  train / val          : {self.stats['train_count']} / {self.stats['val_count']}\n"
            f"  augmented            : {self.stats['augmented_count']}"
        )
