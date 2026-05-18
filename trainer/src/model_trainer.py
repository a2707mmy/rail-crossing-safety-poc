"""CustomTrainer - YOLO 模型微調封裝

職責 (計畫書 §4.3, 訓練協作手冊 Phase 2):
1. 載入 yolov8m.pt 預訓練權重
2. 凍結骨幹網路 (freeze backbone) 進行漸進式微調
3. Cosine annealing learning rate + Early stopping 防過擬合
4. 混合精度訓練 (amp=True) - 適配 RTX 3060 12GB
5. 訓練後匯出 runs/.../best.pt 為 models/best_rail.pt
6. 動態回報 GPU 溫度與 VRAM (透過 nvidia-smi)

Recall 優先設計:
    平交道安全的根本訴求 - 寧可有假警報 (FP), 絕不允許漏報 (FN).
    Ultralytics 預設的 fitness = 0.1*mAP50 + 0.9*mAP50-95 對 Recall 已有相當權重,
    但實務驗證時仍以 Recall (尤其 small objects 如遠處機車) 為主要關注指標.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ultralytics import YOLO


logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """訓練超參數設定 (對應 config.yaml 中 model + training 區段).

    預設值經 RTX 3060 12GB VRAM 驗證, 啟用 amp=True 後可承載 batch=24.
    """

    pretrained_weights: Path
    dataset_yaml: Path
    runs_dir: Path
    output_weights: Path
    run_name: str = "rail_train"
    epochs: int = 200
    batch_size: int = 24
    img_size: int = 640
    freeze_layers: int = 10
    early_stopping_patience: int = 50
    amp: bool = True
    device: str = "cuda"
    workers: int = 4
    lr0: float = 0.01
    lrf: float = 0.01  # final_lr = lr0 * lrf (cosine 末端比例)
    cos_lr: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


class CustomTrainer:
    """封裝 Ultralytics YOLO 訓練流程, 暴露最小且穩定的介面.

    使用範例:
        trainer = CustomTrainer(config)
        results = trainer.start_training()
        trainer.export_model()
    """

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self._validate_paths()
        self.model: YOLO | None = None
        self._last_run_dir: Path | None = None

    def _validate_paths(self) -> None:
        if not self.config.pretrained_weights.exists():
            raise FileNotFoundError(
                f"Pretrained weights not found: {self.config.pretrained_weights}"
            )
        if not self.config.dataset_yaml.exists():
            raise FileNotFoundError(
                f"dataset.yaml not found: {self.config.dataset_yaml}"
            )
        self.config.runs_dir.mkdir(parents=True, exist_ok=True)
        self.config.output_weights.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # start_training - 主要訓練入口
    # ------------------------------------------------------------------ #

    def start_training(self, resume: bool = False) -> Any:
        """啟動 YOLO 訓練.

        Args:
            resume: True 則從 runs_dir 上次中斷的 checkpoint 接續.
                    硬體中斷 / OOM 後可直接呼叫 trainer.start_training(resume=True).
        """
        self.model = YOLO(str(self.config.pretrained_weights))
        gpu_snap = self._query_gpu_status()
        if gpu_snap:
            logger.info("GPU pre-train snapshot: %s", gpu_snap)

        logger.info(
            "Starting training: epochs=%d, batch=%d, imgsz=%d, freeze=%d, amp=%s",
            self.config.epochs,
            self.config.batch_size,
            self.config.img_size,
            self.config.freeze_layers,
            self.config.amp,
        )

        results = self.model.train(
            data=str(self.config.dataset_yaml),
            epochs=self.config.epochs,
            batch=self.config.batch_size,
            imgsz=self.config.img_size,
            device=self.config.device,
            workers=self.config.workers,
            # 微調策略
            freeze=self.config.freeze_layers,
            cos_lr=self.config.cos_lr,
            lr0=self.config.lr0,
            lrf=self.config.lrf,
            patience=self.config.early_stopping_patience,
            # 混合精度
            amp=self.config.amp,
            # 輸出路徑
            project=str(self.config.runs_dir),
            name=self.config.run_name,
            exist_ok=True,
            resume=resume,
            # 其餘可由 extra 覆蓋
            **self.config.extra,
        )

        self._last_run_dir = self._infer_last_run_dir()
        post_snap = self._query_gpu_status()
        if post_snap:
            logger.info("GPU post-train snapshot: %s", post_snap)

        return results

    def _infer_last_run_dir(self) -> Path | None:
        """推測 Ultralytics 實際寫入的 run 目錄 (含可能的 train, train2, train3 ...)."""
        if self.model is None or self.model.trainer is None:
            return None
        try:
            return Path(self.model.trainer.save_dir)
        except AttributeError:
            base = self.config.runs_dir / self.config.run_name
            return base if base.exists() else None

    # ------------------------------------------------------------------ #
    # export_model - 匯出最佳權重
    # ------------------------------------------------------------------ #

    def export_model(self) -> Path:
        """複製 best.pt 至 config.output_weights, 供推論系統使用.

        Returns:
            output_weights 的絕對路徑.
        """
        if self._last_run_dir is None:
            self._last_run_dir = self._infer_last_run_dir()
        if self._last_run_dir is None:
            raise RuntimeError("No completed run directory detected. Did training finish?")

        best_pt = self._last_run_dir / "weights" / "best.pt"
        if not best_pt.exists():
            raise FileNotFoundError(f"best.pt not found at {best_pt}")

        shutil.copy2(best_pt, self.config.output_weights)
        logger.info("Exported model: %s -> %s", best_pt, self.config.output_weights)
        return self.config.output_weights

    # ------------------------------------------------------------------ #
    # _query_gpu_status - GPU 動態監控
    # ------------------------------------------------------------------ #

    @staticmethod
    def _query_gpu_status() -> dict[str, int] | None:
        """以 nvidia-smi 取得 GPU 溫度 / VRAM / 使用率.

        失敗時回傳 None (例如 nvidia-smi 不在 PATH, 或 timeout).
        """
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None
        try:
            temp, mem_used, mem_total, util = (int(x.strip()) for x in out.strip().split(","))
        except ValueError:
            return None
        return {
            "temp_c": temp,
            "mem_used_mb": mem_used,
            "mem_total_mb": mem_total,
            "gpu_util_pct": util,
        }
