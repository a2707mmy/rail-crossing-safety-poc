"""RailCrossing_Trainer 訓練主程式

讀取 config.yaml, 串接 DatasetPreparer 與 CustomTrainer, 一鍵完成:
    raw 資料 -> YOLO 格式 -> Albumentations 擴增 -> dataset.yaml -> 訓練 -> 匯出 best_rail.pt

使用範例:
    # 啟用 conda 環境 (一次性 dot-source)
    . .\\activate.ps1

    # 完整流程
    python train_main.py

    # 跳過資料準備 (已存在 processed 結構, 只想重跑訓練)
    python train_main.py --skip-prep

    # 從上次中斷處續訓
    python train_main.py --resume

    # 覆蓋 epochs (覆蓋 config.yaml 的值)
    python train_main.py --epochs 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import yaml

from src.dataset_preparer import DatasetPreparer
from src.model_trainer import CustomTrainer, TrainerConfig


PROJECT_ROOT = Path(__file__).parent.resolve()


def setup_logging(level: str, log_file: Path | None) -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        )
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RailCrossing trainer entry point")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    p.add_argument("--skip-prep", action="store_true", help="略過資料準備, 直接訓練")
    p.add_argument("--resume", action="store_true", help="從上次中斷的 checkpoint 接續")
    p.add_argument("--epochs", type=int, help="覆寫 config.yaml 的 epochs")
    p.add_argument("--batch", type=int, help="覆寫 config.yaml 的 batch_size")
    p.add_argument("--dry-run", action="store_true", help="只做資料準備, 不啟動訓練")
    return p.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_path(value: str | Path) -> Path:
    """將相對路徑相對於 PROJECT_ROOT 解析."""
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def run_dataset_pipeline(config: dict[str, Any]) -> Path:
    """執行 parse -> convert -> augment -> generate dataset.yaml.

    Returns:
        產生的 dataset.yaml 路徑.
    """
    ds_cfg = config["dataset"]
    preparer = DatasetPreparer(
        raw_dir=resolve_path(ds_cfg["raw_dir"]),
        processed_dir=resolve_path(ds_cfg["processed_dir"]),
        val_ratio=ds_cfg.get("val_ratio", 0.2),
        seed=ds_cfg.get("seed", 42),
    )

    annotations = preparer.parse_annotations(format=ds_cfg.get("annotation_format", "auto"))
    if not annotations:
        raise RuntimeError(
            f"No annotations parsed from {preparer.raw_dir}. "
            "Place YOLO/VOC/COCO data in data/raw/ first."
        )

    preparer.convert_to_yolo(annotations)
    preparer.apply_augmentations(multiplier=ds_cfg.get("augmentation_multiplier", 3))
    dataset_yaml = preparer.generate_dataset_yaml()

    logger = logging.getLogger("dataset_pipeline")
    logger.info("\n%s", preparer.report())
    return dataset_yaml


def build_trainer(config: dict[str, Any], dataset_yaml: Path, args: argparse.Namespace) -> CustomTrainer:
    tcfg = config["trainer"]
    trainer_cfg = TrainerConfig(
        pretrained_weights=resolve_path(tcfg["pretrained_weights"]),
        dataset_yaml=dataset_yaml,
        runs_dir=resolve_path(tcfg["runs_dir"]),
        output_weights=resolve_path(tcfg["output_weights"]),
        run_name=tcfg.get("run_name", "rail_train"),
        epochs=args.epochs if args.epochs else tcfg.get("epochs", 200),
        batch_size=args.batch if args.batch else tcfg.get("batch_size", 24),
        img_size=tcfg.get("img_size", 640),
        freeze_layers=tcfg.get("freeze_layers", 10),
        early_stopping_patience=tcfg.get("early_stopping_patience", 50),
        amp=tcfg.get("amp", True),
        device=tcfg.get("device", "cuda"),
        workers=tcfg.get("workers", 4),
        lr0=tcfg.get("lr0", 0.01),
        lrf=tcfg.get("lrf", 0.01),
        cos_lr=tcfg.get("cos_lr", True),
        extra=tcfg.get("extra") or {},
    )
    return CustomTrainer(trainer_cfg)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    log_file = resolve_path(log_cfg["file"]) if log_cfg.get("file") else None
    setup_logging(log_cfg.get("level", "INFO"), log_file)
    logger = logging.getLogger("train_main")
    logger.info("=== RailCrossing Trainer started ===")
    logger.info("Config: %s", args.config)

    # 1. 資料準備階段
    if args.skip_prep or config["dataset"].get("skip_preparation_if_processed_exists", False):
        # 已有 processed/dataset.yaml 即可
        dataset_yaml = resolve_path(config["dataset"]["processed_dir"]) / "dataset.yaml"
        if not dataset_yaml.exists():
            logger.error("dataset.yaml not found at %s - cannot skip preparation", dataset_yaml)
            return 2
        logger.info("Skipping dataset preparation, using existing %s", dataset_yaml)
    else:
        dataset_yaml = run_dataset_pipeline(config)

    if args.dry_run:
        logger.info("--dry-run set: dataset prepared, exiting before training.")
        return 0

    # 2. 訓練階段
    resume = args.resume or config["trainer"].get("resume", False)
    trainer = build_trainer(config, dataset_yaml, args)
    trainer.start_training(resume=resume)

    # 3. 匯出最佳權重
    exported = trainer.export_model()
    logger.info("Training complete. Best weights at: %s", exported)
    return 0


if __name__ == "__main__":
    sys.exit(main())
