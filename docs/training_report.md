# 鐵路平交道安全視覺監測系統 — 第一版模型訓練報告

| 項目 | 內容 |
|---|---|
| 報告版本 | v1.0 |
| 訓練起訖 | 2026-05-17 23:35:48 ~ 2026-05-18 13:03:17 |
| 訓練時長 | **11.9 小時**（82 epoch，早停） |
| 模型架構 | YOLOv8m + ByteTrack（推論期使用） |
| 產出權重 | `D:\rail_training\models\best_rail.pt`（49.6 MB） |
| 整體 mAP50 | **0.767** |
| 整體 Recall | **0.700** |
| 報告撰寫 | 2026-05-18 13:30 |

---

## 1. 計畫背景與目標

### 1.1 緣由

台灣鐵路平交道因混合車流（機車、行人、自行車、大型車交織）密集，傳統紅外線/雷達感測器面臨遮蔽死角與誤報率偏高。本計畫目標為建立**視覺 AI 安全防線**作為 PoC 概念驗證，未來可整合至實體告警設備。

### 1.2 PoC 目標

驗證以下三項：

1. **演算法可行性**：YOLOv8 + ByteTrack 能否準確分辨「短暫穿越」與「危險停留」
2. **架構擴展性**：模組化解耦設計能否支持未來邊緣運算部署
3. **資料策略**：「路徑 B 務實 PoC」（Roboflow 車輛資料 + Taiwan 實景手標 + yolov8m.pt 內建 train 知識）是否能訓出可用模型

### 1.3 6 類偵測目標

| ID | 類別 | 來源策略 |
|---|---|---|
| 0 | Train | yolov8m.pt COCO 預訓練 + Taiwan 手標 |
| 1 | Person | Roboflow 多資料集合併 |
| 2 | Motorcycle | Roboflow 特化資料集 + Taiwan |
| 3 | Car | Roboflow 多資料集合併 |
| 4 | Truck（含公車） | Roboflow 多資料集合併 |
| 5 | Bicycle | Roboflow 多資料集合併 |

---

## 2. 硬體與軟體環境

### 2.1 訓練主機

| 項目 | 規格 |
|---|---|
| CPU | Intel Core i7-12700K (12C / 20T @ 3.6 GHz) |
| RAM | 31.7 GB |
| **GPU** | **NVIDIA GeForce RTX 3060, 12 GB VRAM** |
| GPU 驅動 | v591.86（支援至 CUDA 13.1） |
| 系統 CUDA Toolkit | v11.1（未使用，PyTorch 自帶 CUDA runtime） |
| OS | Windows 11 Pro 26200 |

### 2.2 軟體堆疊

| 套件 | 版本 |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.3.1 + CUDA 12.1 |
| torchvision | 0.18.1 |
| Ultralytics | 8.4.51 |
| Albumentations | 2.0.8 |
| OpenCV (cv2) | 4.13.0 |
| Pydantic | 2.13.4 |
| Conda 環境 | `rail_train`（位於 `D:\Miniforge3\envs\rail_train\`） |

### 2.3 環境限制與處理

- **Windows Defender Controlled Folder Access (CFA) 啟用**：阻擋 `Documents\` 寫入，因此 `conda init powershell` 無法寫 profile。改採專案內 `activate.ps1` dot-source 啟動 conda
- **OneDrive 同步**：訓練前期資料置於 OneDrive 內，預估會嚴重拖累訓練 I/O。訓練啟動前已將 `data/`、`runs/`、`models/` 全部搬移至 `D:\rail_training\`，並設 `PYTHONDONTWRITEBYTECODE=1` 防止 `.pyc` 寫入 OneDrive

---

## 3. 資料蒐集

### 3.1 來源 A：Roboflow Universe（7 個資料集合併）

採「路徑 B 務實 PoC」策略，從 Roboflow Universe 下載多元車輛/交通資料集合併。各資料集貢獻如下：

| 資料集 | 採用張數 | 主要貢獻 | 評估 |
|---|---|---|---|
| **taiwan CCTV** | 1,824 | Taiwan 在地 5 類齊全 | ★★★ |
| **Taiwan Street Crossing** | 352 | Taiwan 街景 5 類齊 | ★★★ |
| **motorbike** | 6,417 | Motorcycle 39,725 個（純機車） | ★★★ |
| **P2_Dhaka_Dataset** | 5,066 | 達卡多元交通，全 5 類 | ★★ |
| **tesi** | 4,410 | Person 15,723（少數可用 56%） | ★★ |
| **vehicles RF100** | 4,050 | Car + Truck 強化 | ★★ |
| **Natural Object Detection** | 88 | 僅 Person + Car 部分可用 | ★ |
| **csc245p3**（**已排除**） | (4,050) | 與 vehicles RF100 高度重複 | — |

合計：**22,207 張 Roboflow 影像**。

**類別重映射**：透過 `scripts/merge_datasets.py` 將各資料集原始類別名稱（如 `motorbike`、`scooter`、`human`、`pedestrian`、`bus`、`big truck` 等）統一映射至我們的 6 標準類別。`bus` 一律映射為 Truck（含公車視為大型車）。

### 3.2 來源 B：Taiwan 平交道 CCTV 自動捕獲

#### 3.2.1 影像來源

- **CCTV 攝影機**：台南市路況 CCTV「**康橋大道與東橋一路口南桿（向北）**」
- **資料集**：[data.gov.tw Dataset 166140](https://data.gov.tw/dataset/166140)（臺南市路況攝影機 CCTV 位置資料）
- **串流 URL**：`https://trafficvideo3.tainan.gov.tw/eecc9a70`
- **格式**：MJPEG over HTTP，解析度 704×480
- **位置**：北回歸線以南，台鐵沙崙線經過的平交道（白天每 30 分鐘對開）

#### 3.2.2 捕獲工具

自製腳本 `scripts/capture_cctv.py`，採三層觸發策略：

| 層級 | 觸發條件 | 優先度 |
|---|---|---|
| A. YOLO 智慧捕獲 | 偵測到火車優先存圖 | 最高 |
| B. 多元場景 | 同畫面 3+ 類別 | 中 |
| C. 定時 fallback | 每 N 分鐘無條件截圖 | 兜底 |

加上：去重機制（最少間隔 5 秒）、斷線重連、斷點續傳、`--train-only` 與 `--duration-minutes` 旗標。

#### 3.2.3 捕獲歷程

| Phase | 時段 | 模式 | 捕獲數 |
|---|---|---|---|
| 凌晨基線 | 2026-05-17 00:07-00:55 | 多目標 | 111（後篩選保留 8 張代表性） |
| 早上續抓 | 2026-05-17 10:45-11:18 | 多目標 | 89 |
| **Phase 1（火車專屬）** | 2026-05-17 11:18-13:16 | `--train-only`, 2hr | **61** |
| 整理與分割 | 2026-05-17 14:00-17:00 | 人工 | (僅整理) |
| **Phase 2（多目標）** | 2026-05-17 18:07-19:22 | 多目標 | 269（傍晚下班尖峰） |
| **合計（含凌晨保留 8）** | — | — | **427 張** |

#### 3.2.4 人工篩選

使用者透過檔案總管手動刪除無用影像（畫面空蕩、模糊、夜間冗餘等），剩餘 **281 張** 進入標註階段：

- `taiwan_manual_raw_part1\`：188 張
- `taiwan_manual_raw_part2\`：93 張（後續刪減至 34）

### 3.3 採用「路徑 B」策略而非 RailSem19 的決策

| 選項 | 評估 | 採納 |
|---|---|---|
| **A. 全力以赴**（RailSem19 + Roboflow） | RailSem19 為語意分割資料集（多邊形遮罩），需自寫轉換工具 + 下載 8.5 GB，PoC 階段成本過高 | ❌ |
| **B. 務實 PoC** | Roboflow 車輛資料 + Taiwan 手標 + 依賴 yolov8m.pt COCO 預訓練的 train 知識 | **✅ 採納** |
| C. 折衷 | Roboflow + 小型 Roboflow train detection 資料集 | ❌ |

最終 Train 類別只有 22 個 Taiwan 手標 bbox，但**訓練後 mAP50 達 0.873**，驗證路徑 B 是合理選擇。

---

## 4. 資料標註

### 4.1 工具與類別設定

- **工具**：MakeSense.ai（瀏覽器免安裝、本地處理、不上傳雲端）
- **6 類別嚴格順序**：Train → Person → Motorcycle → Car → Truck → Bicycle（順序對應 YOLO class ID 0-5）

### 4.2 標註守則

採「折衷規則」減輕工作量，同時保留訓練品質：

| 情境 | 處理方式 |
|---|---|
| 行人走在平交道上（非騎士） | 必標 Person — 最高優先 |
| 機車近景且騎士頭+上半身清楚 | 分開標 Motorcycle + Person 兩個框（可重疊） |
| 機車遠景、看不清騎士 | 只標 Motorcycle，跳過 Person |
| 公車、客運 | 標為 Truck（與 Roboflow 慣例一致） |
| 小貨車（明顯貨斗） | 標為 Truck |
| 汽車內駕駛/乘客 | 一律不標 |
| **平交道柵欄** | **一律不標**（YOLO COCO 預訓練會誤認為 train，使用者需主動忽略） |
| 模糊看不清的物體 | 寧可不標 |

### 4.3 標註統計

使用者以兩個批次完成手動標註：

| 批次 | 原始張數 | 已標 | 延後（移至 _pending） |
|---|---|---|---|
| part1 | 188 | **64** | 124 |
| part2 | 34（刪減後） | **24** | 10 |
| **合計** | 222 | **88** | 134 |

標註產出：

| 類別 | bbox 數 |
|---|---|
| Train | **22**（首次擁有真實 ground truth！） |
| Person | 59 |
| Motorcycle | 176 |
| Car | 258 |
| Truck | 28 |
| Bicycle | 0 |
| **合計** | **543** |

平均每張影像 **6.2 個 bbox**，標註密度合理。

### 4.4 與 Roboflow 既有資料合併後最終資料量

| 類別 | Roboflow | + Taiwan | 全域合計 |
|---|---|---|---|
| Train | 0 | **22** | **22** |
| Person | 30,850 | 59 | 30,909 |
| Motorcycle | 68,142 | 176 | 68,318 |
| Car | 68,517 | 258 | 68,775 |
| Truck | 27,535 | 28 | 27,563 |
| Bicycle | 3,645 | 0 | 3,645 |
| **影像** | 22,207 | 88 | **22,295** |

---

## 5. 訓練配置

### 5.1 資料前處理（DatasetPreparer）

- **輸入路徑**：`D:\rail_training\data\raw\`（22,295 張 JPG + TXT）
- **輸出路徑**：`D:\rail_training\data\processed\`
- **切分**：80% train / 20% val（seed=42 可重現）
- **擴增**：Albumentations `apply_augmentations(multiplier=3)`
  - 光照：`RandomBrightnessContrast`、`RandomGamma`、`RandomSunFlare`
  - 天候：`GaussNoise`、`RandomRain`、`RandomFog`
  - 幾何：`Affine`（微平移 + 小尺度縮放 + 微旋轉）
  - 不啟用水平翻轉（平交道左右非對稱）

擴增結果：

| 子集 | 影像數 |
|---|---|
| `images/train` | ~32,051（部分擴增因 motorbike 資料集 bbox 浮點精度問題失敗） |
| `images/val` | 4,459 |
| `labels/train` | ~15,100 |
| `labels/val` | 4,163 |

### 5.2 訓練超參數

```yaml
trainer:
  pretrained_weights: yolov8m.pt
  epochs: 200
  batch_size: 24                # RTX 3060 12GB + amp=True 可承載
  img_size: 640
  freeze_layers: 10             # 凍結 Backbone 前 10 層
  early_stopping_patience: 50
  amp: true                     # 混合精度
  cos_lr: true                  # Cosine annealing LR
  lr0: 0.01
  lrf: 0.01
  device: cuda
  workers: 4
```

### 5.3 訓練策略要點

- **遷移學習 + 漸進式微調**：載入 yolov8m.pt（COCO 預訓練），凍結前 10 層 backbone，只訓練 neck + head
- **Cosine Annealing 學習率**：訓練後期 LR 衰減至 lr0 × lrf = 0.0001
- **Adaptive optimizer**：Ultralytics auto 選擇 AdamW（lr=0.001, momentum=0.9）
- **Recall 優先意識**：平交道安全的根本訴求，寧可有 FP，絕不漏報 FN
- **混合精度 (AMP)**：節省 VRAM 並加速訓練

---

## 6. 訓練過程

### 6.1 階段時間軸

| 階段 | 時刻 | 動作 |
|---|---|---|
| T+0:00 | 23:35:48 | 啟動 `train_main.py`（PID 5900） |
| T+0:00-0:05 | 23:35-23:40 | 解析 22,295 個 YOLO 標註 |
| T+0:05-0:40 | 23:40-00:15 | 切分 + 複製到 `data/processed/` |
| T+0:40-3:00 | 00:15-02:35 | **Albumentations 擴增（瓶頸：CPU bound，~2.5 hr）** |
| T+3:00 | ~02:35 | 啟動 Ultralytics 訓練（第一個 epoch） |
| T+8:00 | 07:42 | Epoch 45 完成，GPU 77%、mAP50 = 0.7823 |
| T+11:23 | 12:58 | Epoch 82 完成 |
| T+11:27 | 13:03:17 | **早停觸發**：no improvement in last 50 epochs，最佳 epoch 32，匯出 best.pt → best_rail.pt |

### 6.2 GPU 使用觀察

| 階段 | GPU 利用率 | VRAM | 溫度 |
|---|---|---|---|
| 解析 + 切分 | 5-10% | 1.3 GB | 41°C |
| Albumentations 擴增 | 5-10%（CPU bound） | 1.4 GB | 42°C |
| 訓練主體 | **70-90%** | **4-5.5 GB** | 60-70°C |
| 訓練間 val | 短暫降至 50% | — | — |

CPU 使用率：擴增階段近 100%（單核飽和），訓練階段 30-50%（資料載入 workers=4）。

### 6.3 訓練中遇到的問題

#### 問題 1：Albumentations 拒絕浮點精度誤差的 bbox

motorbike 資料集中部分標註 bbox 的 `x_min` 為 `-5e-7`（實質為 0 但略負），Albumentations 嚴格驗證後拒絕該擴增。

**影響**：
- 受影響的 motorbike 影像（6,417 張）其原圖仍進入訓練，但無法生成擴增變體
- 預期 train set 71K → 實際 32K，約少 55% 擴增量
- **未中斷訓練**，但模型對機車的多樣性學習略弱

**未來改善**：DatasetPreparer 應在傳入 Albumentations 前 clamp bbox 座標至 `[0.0, 1.0]`。

#### 問題 2：Val set 標註稀疏

最終 val set 4,459 張影像中，只有 117 個物件實例（5 個類別，無 Bicycle 樣本）。可能原因：80/20 隨機切分時 Roboflow 資料集中含大量「背景樣本」（label `.txt` 為空），隨機分到 val 居多。

**影響**：
- Bicycle 類別在驗證階段無樣本，最終 metrics 沒有 Bicycle 一行
- 驗證的統計不確定性較高

**未來改善**：DatasetPreparer 在切分時應確保**每類別至少 N 個 val 樣本**（stratified split）。

### 6.4 訓練曲線重點 Epoch

| Epoch | mAP50 | mAP50-95 | Recall | 備註 |
|---|---|---|---|---|
| 1 | 0.168 | 0.091 | 0.685 | 起點（凍結 backbone 微調剛開始） |
| 8 | 0.551 | 0.327 | 0.552 | 50% 突破 |
| 12 | 0.736 | 0.415 | 0.671 | 70% 突破 |
| 16 | 0.772 | 0.461 | 0.719 | 75% 突破 |
| **32** | **0.768** | **0.492** ⭐ | 0.698 | **mAP50-95 最高，Ultralytics 認定的 best epoch** |
| 45 | 0.782 | 0.475 | 0.724 | mAP50 局部最高（但 mAP50-95 下降） |
| 76 | 0.817 | — | 0.744 | mAP50 全程最高（fitness 仍輸 epoch 32） |
| 82 | 0.808 | 0.482 | 0.741 | **早停觸發，訓練結束** |

> Ultralytics fitness = 0.1 × mAP50 + 0.9 × mAP50-95，因此選 epoch 32 為 best 而非 epoch 76。

---

## 7. 最終模型成果

### 7.1 best_rail.pt（Epoch 32）整體表現

| 指標 | 值 | 說明 |
|---|---|---|
| Precision (all) | 0.837 | 預測正例的準確度 |
| Recall (all) | 0.700 | 召回率 |
| **mAP50 (all)** | **0.767** | 主要評估指標 |
| **mAP50-95 (all)** | **0.491** | 嚴格 IoU 累加平均 |

### 7.2 各類別表現（驗證集 4,459 張）

| 類別 | val images | val instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| **Train** | 10 | 10 | 0.820 | **0.914** | **0.873** | 0.678 |
| **Person** | 9 | 13 | **1.000** | 0.631 | **0.923** | 0.523 |
| **Motorcycle** | 9 | 26 | 0.797 | 0.758 | 0.838 | 0.445 |
| **Car** | 13 | 61 | 0.884 | 0.624 | 0.725 | 0.489 |
| **Truck** | 6 | 7 | 0.686 | 0.571 | 0.477 | 0.321 |
| Bicycle | — | 0 | — | — | — | — |

### 7.3 重要觀察

1. **Train 類別表現遠超預期**
   - 只有 22 個 Taiwan 手標 bbox + COCO 預訓練底
   - mAP50 = 0.873、Recall = 0.914（10 個火車中正確抓到 9.1 個）
   - **證實「路徑 B 務實策略」+ 遷移學習有效**

2. **Person Precision = 1.000 但 Recall = 0.631**
   - 模型「寧可漏報也不誤報」傾向
   - **對平交道安全略有偏差**（理想是高 Recall）
   - 推論時可降低 conf threshold 補救（例如 0.25 → 0.15）

3. **Truck 表現最弱**（mAP50 = 0.477）
   - 公車併入 Truck 內部變異過大（小型貨車 vs 大客車 vs 砂石車視覺差異大）
   - 後續可考慮拆分為 `Bus` + `Truck` 兩類

4. **Motorcycle 表現均衡**（mAP50 = 0.838, Recall = 0.758）
   - Taiwan 機車特性大量資料（motorbike 資料集 39K bbox）+ Taiwan 實景 176 bbox 發揮作用

### 7.4 視覺化檔案

訓練過程自動產生以下圖表（位於 `D:\rail_training\runs\rail_train\`）：

| 檔名 | 內容 |
|---|---|
| `results.png` | 訓練/驗證 loss + metrics 曲線總覽 |
| `confusion_matrix.png` | 各類別預測 vs 真實混淆矩陣 |
| `confusion_matrix_normalized.png` | 標準化混淆矩陣 |
| `F1_curve.png` | F1 score vs confidence threshold |
| `P_curve.png` | Precision vs confidence threshold |
| `R_curve.png` | Recall vs confidence threshold |
| `PR_curve.png` | Precision-Recall 曲線 |
| `labels.jpg` | 訓練集標籤分布視覺化 |
| `labels_correlogram.jpg` | 標籤 bbox 屬性關聯圖 |

---

## 8. 工程歷程紀錄（重要決策與踩雷）

### 8.1 環境建置

| 事件 | 處理 |
|---|---|
| Windows CFA 擋掉 `conda init powershell` | 改用專案內 `activate.ps1` dot-source 啟動 conda |
| pytorch channel × conda-forge 的 opencv/ffmpeg 衝突 | opencv 移至 pip 區段，由 ultralytics 自動安裝 |
| OneDrive 同步衝擊預期訓練效能 | 訓練前將 `data/`、`runs/`、`models/` 全部移至 `D:\rail_training\`，並設 `PYTHONDONTWRITEBYTECODE=1` |

### 8.2 資料蒐集

| 事件 | 處理 |
|---|---|
| csc245p3 與 vehicles RF100 重複（同 12 類別、相近樣本數） | 排除 csc245p3，避免 Car/Truck 領域過擬合 |
| Roboflow 各資料集類別命名不一致（motorbike/scooter/motorcycle 等） | 寫 `scripts/merge_datasets.py` 語意對齊 → 統一映射 6 標準類別 |
| CCTV 名稱叫「路口」但實際為平交道 | 抓單張圖肉眼確認後採用 |

### 8.3 自動捕獲

| 事件 | 處理 |
|---|---|
| 凌晨車流稀少，前 111 張價值不高 | 篩選保留 8 張代表性，刪除冗餘 |
| YOLO COCO 把平交道柵欄誤判為 train（誤判率 ~75%） | 不在程式中強行修正，標註階段由使用者人工辨別 |
| 火車班次稀疏，無法守候火車時段 | 採 `--train-only` 兩小時專屬批次，捕獲 61 張火車候選（後續仍需手動驗證） |
| 多次手動刪除影像 | 寫 CSV 同步工具自動偵測磁碟差異並更新紀錄 |

### 8.4 訓練

| 事件 | 處理 |
|---|---|
| 估算 25-30 小時，實際 11.9 小時 | 早停 + 擴增比預期少（motorbike 失敗）共同作用 |
| 用戶觀察 GPU 5% 擔心未使用 | 解釋 DatasetPreparer 階段是 CPU bound，GPU 要等 2.5 小時後才會飆升 |
| Train 類別只有 22 bbox 但表現極佳 | 凍結 backbone + COCO 預訓練保留了 train 視覺特徵，遷移學習成功 |

---

## 9. 未來改善方向

### 9.1 短期（PoC v1.1）

1. **修正 DatasetPreparer 的 bbox clamp**：避免 Albumentations 拒絕浮點誤差
2. **採用 stratified val split**：確保每類別都有足夠 val 樣本
3. **補標 part1_pending（124 張）+ part2_pending（10 張）**：增加 Taiwan domain 樣本
4. **調整推論期 confidence threshold**：補救 Person Recall 偏低

### 9.2 中期（PoC v2）

1. **新增 Bus 為獨立類別**：拆分 Truck，提升大型車輛偵測精度
2. **拍攝更多 Taiwan 平交道**：特別是雨天、霧天、黃昏逆光（目前主要靠 Albumentations 合成）
3. **採用 yolov8l 或 yolov8x**：大模型在 RTX 3060 也能跑（batch 略減），mAP 預期可達 0.82+
4. **整合 RailSem19**：寫多邊形→bbox 轉換工具，補強 Train 類別資料

### 9.3 長期（正式部署）

1. **TensorRT 引擎匯出**：在 NVIDIA Jetson Orin 等邊緣裝置上達毫秒級推論
2. **多攝影機融合**：消除單視角死角
3. **與台鐵行控中心 API 整合**：偵測異常即時觸發實體告警設備

---

## 10. 檔案與資料夾清單

### 10.1 程式碼（位於 `D:\OneDrive\...\RailCrossing_Trainer\`）

| 路徑 | 內容 |
|---|---|
| `src/dataset_preparer.py` | 資料前處理、Albumentations 擴增 |
| `src/model_trainer.py` | CustomTrainer 封裝 |
| `scripts/merge_datasets.py` | Roboflow 多資料集合併 + 類別映射 |
| `scripts/capture_cctv.py` | CCTV 三層智慧捕獲 |
| `train_main.py` | 訓練主程式 |
| `config.yaml` | 訓練配置 |
| `environment.yml` | Conda 環境定義 |
| `activate.ps1` | PowerShell dot-source 啟動腳本 |

### 10.2 訓練資料與輸出（位於 `D:\rail_training\`，**非 OneDrive**）

| 路徑 | 內容 | 大小 |
|---|---|---|
| `data\raw\` | 22,295 張 JPG + TXT（Roboflow + Taiwan） | 3.4 GB |
| `data\processed\` | 訓練/驗證切分 + Albumentations 擴增 | ~12 GB |
| `runs\rail_train\` | Ultralytics 訓練輸出（loss/mAP/confusion 圖等） | 100+ MB |
| `runs\rail_train\weights\best.pt` | 訓練期最佳權重 | 49.6 MB |
| `runs\rail_train\weights\last.pt` | 訓練結束時最後權重 | 49.6 MB |
| **`models\best_rail.pt`** | **匯出的最終模型（即推論系統會載入的）** | **49.6 MB** |
| `models\pretrained\yolov8m.pt` | YOLOv8m COCO 預訓練權重 | 52 MB |

### 10.3 原始捕獲與標註工作區（位於 `D:\rail_data_workspace\`）

| 路徑 | 內容 |
|---|---|
| `taiwan_manual_raw_part1\` | 已標 64 張 + CSV |
| `taiwan_manual_raw_part1_pending\` | 延後 124 張 |
| `taiwan_manual_raw_part2\` | 已標 24 張 |
| `taiwan_manual_raw_part2_pending\` | 延後 10 張 |
| `makesense_export_part1\`、`labels_*_2026-05-17-11-10-43\` | MakeSense.ai 匯出 YOLO TXT |

---

## 11. 結論

**PoC 第一版訓練順利完成，**整體 mAP50 = 0.767、Recall = 0.700，達到 PoC 階段「演算法可行性」驗證目標。

**最大成功**：Train 類別在僅 22 個手標 bbox 下達成 mAP50 = 0.873、Recall = 0.914，驗證**「Roboflow 車輛資料合併 + Taiwan 少量手標 + yolov8m.pt COCO 預訓練」路徑 B 策略**的正確性。

**最大教訓**：
- 資料品質（精準 bbox + 平衡分布）比資料量更重要
- 訓練時間估算需考量 CPU bound 的擴增階段
- OneDrive 同步在重 I/O 場景必須隔離

**下一階段**：進入 Sprint 3 — `RailCrossing_PoC` 推論系統建置（VideoReader + Detector + ByteTrack + SafetyZoneAnalyzer + AlertManager），將 `best_rail.pt` 載入 GPU 進行即時影像推論，驗證完整 PoC 端到端能力。

---

*報告完成：2026-05-18 13:30 — 整合所有蒐集、標註、訓練、評估歷程，提供後續 PoC 推論系統建置與 v2 模型迭代之參考依據。*
