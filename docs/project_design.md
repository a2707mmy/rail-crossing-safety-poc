# Rail Crossing Safety Visual Monitoring System — Design Document

> Proof-of-Concept for a computer-vision-based safety monitoring system targeting railway level crossings with dense mixed-traffic flows (vehicles, motorcycles, pedestrians).

---

## 目錄

1. [專案概述](#1-專案概述)
2. [背景與動機](#2-背景與動機)
3. [PoC 目標](#3-poc-目標)
4. [核心技術選型](#4-核心技術選型)
5. [系統架構](#5-系統架構)
6. [資料策略](#6-資料策略)
7. [模型訓練流水線](#7-模型訓練流水線)
8. [推論系統流水線](#8-推論系統流水線)
9. [延伸功能](#9-延伸功能)
10. [開發方法論](#10-開發方法論)
11. [硬體需求](#11-硬體需求)
12. [PoC 驗收標準](#12-poc-驗收標準)
13. [風險管理](#13-風險管理)
14. [未來擴展路徑](#14-未來擴展路徑)

---

## 1. 專案概述

本專案是針對**鐵路平交道安全監測**的概念驗證 (Proof-of-Concept, PoC)，採用電腦視覺技術建立一道虛擬安全防線。系統能夠：

- **辨識**進入平交道區域的物件類別（車輛、行人、機車等）
- **追蹤**每個物件的跨幀軌跡
- **計時**物件在淨空區內的停留時間
- **判定**停留超過安全閾值即觸發告警
- **保存**告警事件並錄製事發前後片段供事後分析

整體目標：以軟體定義的監測系統補強傳統實體感測器的盲區，為平交道安全管理帶來主動性、可擴展性、高訊噪比的解決方案。

---

## 2. 背景與動機

### 2.1 平交道安全的挑戰

人口稠密都會區的鐵路平交道具備以下實務挑戰：

- **混合交通**：機車、自行車、行人、大型車輛交織通行，特別是亞洲區域的高機車密度
- **遮蔽問題**：物體可能因柵欄、其他車輛、號誌設施而部分遮蔽
- **時空變異**：日夜、晴雨、季節變化造成的視覺特徵差異極大
- **長尾分佈**：夜間光暈、雨天反光、霧天能見度等罕見場景的資料稀缺

### 2.2 傳統感測器的局限

紅外線、雷達、光學雷射等實體感測器**只能偵測「有物體阻擋」**，無法回答：
- 該物體**是什麼**（類別）？
- 該物體**停留多久**？
- 是否為**威脅性**停留（停在軌道上 vs 短暫穿越）？

而視覺 AI 系統能進一步辨識物件類別與行為，過濾掉短暫穿越的車輛，**專注於具實質威脅的停留事件**，大幅降低誤報率。

### 2.3 軟體定義監測的價值

相較於大規模埋設新的硬體感測器：
- **成本效益**：可結合既有 CCTV 攝影機升級
- **快速迭代**：演算法可遠端更新，無需現場施工
- **可擴展性**：同一套架構可延伸至車站月台、軌道邊坡入侵偵測等場景
- **資料資產**：訓練過程累積的標註資料庫成為長期數位資產

---

## 3. PoC 目標

本 PoC 階段聚焦於三大驗證：

### G1. 演算法可行性
驗證「**YOLOv8 + ByteTrack + 多邊形 ROI + 停留計時**」的組合能在實際 CCTV 影像上：
- 正確辨識 6 大類關注物件
- 維持跨幀追蹤一致性
- 準確區分「短暫穿越」與「危險停留」

### G2. 架構擴展性
採用高度模組化、解耦設計，確保未來能：
- 從試作系統無痛升級為正式產品
- 各模組（影像輸入、AI 辨識、警報輸出）可獨立替換或升級
- 支援邊緣運算部署與多攝影機融合

### G3. 資料策略可行性
驗證「**公開資料集 + 少量在地手動標註 + 預訓練模型遷移學習**」的務實路徑能訓出可用模型，作為日後資料投資的依據。

---

## 4. 核心技術選型

### 4.1 開發語言：Python 3.10+

選用理由：
- AI/ML 領域的事實標準，工具鏈最完整
- 3.10+ 引入結構化模式匹配（`match-case`），優化狀態機與例外處理
- 嚴格型別提示 (Type Hinting) 提升模組介接安全性

### 4.2 物件偵測引擎：YOLOv8 / v11

選擇 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) 作為核心：

- **單階段偵測（One-stage detector）**：將偵測視為單一迴歸問題，毫秒級反應時間
- **無錨框（Anchor-free）**：適應極端尺寸差異的物件（從大型卡車到遠處的小機車）
- **TensorRT 相容**：未來邊緣部署可匯出 `.engine` 格式進一步加速

### 4.3 影像處理基礎：OpenCV

- 串流接收 (`cv2.VideoCapture`) 與緩衝管理
- 自適應直方圖均衡化 (CLAHE) 改善夜間影像對比度
- 多邊形 ROI 判定 (`cv2.pointPolygonTest`)
- 視覺化渲染（bbox、ROI 填充、文字標籤）

### 4.4 物件追蹤：ByteTrack

選擇 ByteTrack（捨棄 SORT / DeepSORT）的理由：

| 演算法 | 對遮蔽的處理 | ID 切換頻率 |
|---|---|---|
| SORT / DeepSORT | **丟棄低分檢測** | 高（遮蔽時追蹤中斷）|
| **ByteTrack** | **分高低分兩階段匹配** | 低（遮蔽時仍能維持追蹤）|

平交道場景常有柵欄、行人遮擋，ByteTrack 在這類情境下能維持物件唯一 ID，為精確停留時間計算提供基礎。

### 4.5 資料擴增：Albumentations

[Albumentations](https://albumentations.ai/) 提供豐富的影像擴增策略，針對平交道實務需求：

- **光照模擬**：`RandomBrightnessContrast`、`RandomGamma`、`SunFlare`（模擬列車頭燈強光）
- **天候模擬**：`GaussNoise`、`RandomRain`、`RandomFog`
- **幾何擾動**：`Affine`（鏡頭震動模擬）

### 4.6 資料模型：Pydantic v2

跨模組資料交換使用 [Pydantic v2](https://docs.pydantic.dev/) 強型別物件，確保介面契約清晰、執行期驗證。

### 4.7 Web 監控：FastAPI + Uvicorn

提供 RESTful API + MJPEG 即時影像串流 + 事件查詢介面，作為延伸功能。

### 4.8 環境管理：Conda + Miniforge

採 Miniforge 而非 Anaconda：
- conda-forge 開源、無商業授權限制
- 避開 Anaconda 商業版 TOS 對組織用戶的限制
- 嚴格的 `environment.yml` 版本鎖定確保跨機器可重現

---

## 5. 系統架構

### 5.1 整體拆分：訓練 ↔ 推論

採用**雙專案結構**：

| 子系統 | 職責 | 依賴特性 |
|---|---|---|
| **Trainer** | 資料前處理、模型訓練、權重匯出 | 重 CPU + GPU、需 Albumentations |
| **PoC** (Inference) | 即時影像推論、安全邏輯、警報派發 | 重 GPU 推論、低延遲、需 Web/DB |

兩者環境完全隔離（獨立 conda env），避免訓練用套件干擾推論性能。

### 5.2 推論系統設計：生產者-消費者模式

傳統電腦視覺腳本常用單一 `while True` 迴圈包辦所有任務，AI 推論時間波動會直接造成影像讀取卡頓掉幀。

本系統採用**非同步佇列 + 多執行緒解耦**：

```
        ┌──────────────────────────────────────────────────────────┐
        │                                                          │
RTSP ──► VideoReader (Thread, Producer)                            │
        │   └─► frame_queue (maxsize=10, drop oldest on full)      │
        │              ↓                                            │
        │         Main Loop (Consumer)                              │
        │              ↓                                            │
        │         Detector (YOLO + ByteTrack)                      │
        │              ↓                                            │
        │      SafetyZoneAnalyzer (ROI + state machine)             │
        │              ↓                                            │
        │         AlertManager ──┬─► cv2.imshow (rendered frame)    │
        │                        ├─► EventStore (SQLite)            │
        │                        ├─► ClipRecorder (event clips)     │
        │                        └─► WebDashboard (live + API)      │
        │                                                          │
        └──────────────────────────────────────────────────────────┘
```

**關鍵設計**：佇列滿時**強制丟棄最舊幀**，保證系統永遠處理最新影像，**寧可畫面跳躍也不允許延遲累積**。

### 5.3 模組責任清單

#### 訓練端 (Trainer)

| 模組 | 職責 |
|---|---|
| `DatasetPreparer` | 解析 VOC/COCO/YOLO 標註、切分 train/val、Albumentations 擴增 |
| `CustomTrainer` | 載入預訓練權重、凍結 backbone、Cosine annealing 微調、匯出 best 權重 |

#### 推論端 (PoC) — 核心 4 模組

| 模組 | 職責 |
|---|---|
| `VideoReader` (StreamManager) | 串流接收、佇列管理、斷線重連 |
| `Detector` (InferenceEngine) | YOLO 推論 + ByteTrack 追蹤、輸出結構化 DetectionResult |
| `SafetyZoneAnalyzer` | ROI 入侵判定、停留計時狀態機、OOM 防護 |
| `AlertManager` | 視覺渲染、Observer 模式事件派發 |

#### 推論端 — 3 延伸模組

| 模組 | 職責 |
|---|---|
| `EventStore` | SQLite 警報事件落地、查詢介面 |
| `ClipRecorder` | 環狀緩衝、事件前後片段自動錄影 |
| `WebDashboard` | FastAPI + MJPEG 推流 + 事件 API |

### 5.4 跨模組資料契約

所有模組透過 Pydantic 物件交換：

```python
class DetectionResult:
    track_id: int          # ByteTrack 唯一 ID
    class_id: int          # 0-5 對應 6 類
    class_name: str
    bbox: list[float]      # [xmin, ymin, xmax, ymax]
    confidence: float

class AnalyzedState:
    danger_detections: list[DetectionResult]
    safe_detections: list[DetectionResult]
    outside_detections: list[DetectionResult]
    alert_active: bool
    new_alert_events: list[AlertEvent]

class AlertEvent:
    timestamp: datetime
    track_id: int
    class_name: str
    duration_seconds: float
    bbox: list[float]
    camera_id: str
```

---

## 6. 資料策略

### 6.1 三階段資料來源

| 階段 | 目標 | 來源類型 |
|---|---|---|
| 1. 國際開源 | 建立基礎特徵認知（鐵路場景共性） | 公開資料庫（Roboflow Universe 等） |
| 2. 地區交通特性 | 強化目標物辨識（機車、行人等地方特性） | 公開行車資料 / 區域交通資料集 |
| 3. 實務場景 | 解決長尾問題（夜間、雨天、特定光照） | 站點 CCTV 截取 + 手動標註 |

### 6.2 標註類別（6 類）

| ID | 類別 | 說明 |
|---|---|---|
| 0 | Train | 鐵路列車（客車、貨車） |
| 1 | Person | 行人（含騎士） |
| 2 | Motorcycle | 機車 / 速克達 |
| 3 | Car | 小客車 / 轎車 / SUV |
| 4 | Truck | 卡車、公車、大型車輛（合併簡化） |
| 5 | Bicycle | 自行車 |

### 6.3 「長尾問題」應對策略

實務環境中的罕見場景（夜間、極端天候）資料稀缺，但這些恰是安全系統最需學會的場景：

- **資料配比規範**：夜間、雨天、霧天、黃昏等視線不佳影像**不低於 30%**
- **合成擴增補強**：Albumentations 對白天清晰影像合成模擬夜間/雨天特徵
- **遷移學習**：採 COCO 預訓練的權重，利用 backbone 已具備的通用視覺特徵

### 6.4 手動標註的工程級守則

無論使用哪種工具（如 MakeSense.ai、LabelImg、CVAT），標註應遵守：

- **盡量貼齊**：bbox 邊緣緊貼物件，不留多餘空白也不切到物件
- **遮蔽也要標**：肉眼能辨識的部分視覺被遮蔽物件仍需標
- **不要漏標**：Recall 優先（漏標的成本高於框錯）
- **多物件分開框**：並肩行走的行人各自獨立框，不要合併
- **模糊不標**：影像太糊無法辨識類別 → 寧可不標
- **不框背景結構**：柵欄、號誌、路標 → 不要視為偵測目標

### 6.5 多資料集合併策略

當合併來自多個來源的資料集時：

- **類別映射**：原資料集的類別名稱（如 `motorbike`、`scooter`、`motorcycle`）需統一映射至標準命名
- **語意對齊**：相似類別合併（如各種公車尺寸 → 統一為 Truck）
- **過濾無關類別**：丟棄不在 6 類範圍內的標註（如交通號誌、動物）
- **避免重複**：高度相似的資料集需擇一，避免訓練分佈過度偏向某個領域

---

## 7. 模型訓練流水線

### 7.1 預訓練權重選擇

採用 **YOLOv8m**（Medium 尺寸）作為微調基底：

| 模型 | 參數量 | 推論速度 (RTX 3060) | mAP@50-95 (COCO) |
|---|---|---|---|
| YOLOv8n | 3.2M | 最快 | 37.3 |
| **YOLOv8m** | 25.9M | **平衡** | **50.2** |
| YOLOv8l | 43.7M | 較慢 | 52.9 |

選 m 尺寸的理由：在消費級 GPU 上維持實時性能，同時準確度足以支援多類別偵測。

### 7.2 遷移學習與微調策略

採取**漸進式微調**而非從頭訓練：

1. **載入 COCO 預訓練權重**（`yolov8m.pt`）
2. **凍結 Backbone 前 N 層**（例如前 10 層）
   - 保留通用視覺特徵（邊緣、紋理、形狀）
   - 只訓練 Neck + Head 適應新類別
3. **Cosine annealing 學習率衰減**
4. **Early Stopping**（patience=50）防過擬合
5. **AMP 混合精度**（節省 VRAM、加速訓練）

### 7.3 效能評估指標

平交道安全應用的特殊指標權重：

| 指標 | 重要性 | 原因 |
|---|---|---|
| **Recall** | **★★★** | 漏報（False Negative）= 真實風險未被偵測，後果嚴重 |
| Precision | ★★ | 誤報（False Positive）造成困擾但可接受 |
| mAP@50 | ★★ | 整體性能基準 |
| mAP@50-95 | ★ | 嚴格 IoU 評估 |
| FPS | ★★★ | 即時性是部署可行性的前提 |

> **設計原則**：寧可有假警報，也絕不允許漏報。

### 7.4 訓練配置範本

```yaml
trainer:
  pretrained_weights: yolov8m.pt
  epochs: 200
  batch_size: 24                # 依 GPU VRAM 調整
  img_size: 640
  freeze_layers: 10             # 凍結 Backbone 前 10 層
  early_stopping_patience: 50
  amp: true                     # 混合精度
  cos_lr: true                  # Cosine annealing
  lr0: 0.01
  lrf: 0.01
  device: cuda
```

---

## 8. 推論系統流水線

### 8.1 VideoReader（生產者）

`cv2.VideoCapture` 跑在獨立執行緒，主迴圈不阻塞：

- 內部 `queue.Queue(maxsize=10)`
- 滿時 `get_nowait()` 丟棄最舊幀（絕不延遲累積）
- 連續讀取失敗 N 次自動觸發重連（指數退避）
- 對外提供 `start()` / `stop()` / `get_latest_frame()` 介面

支援 RTSP、HTTP MJPEG、本地檔案、USB 攝影機等任何 `cv2.VideoCapture` 可接受的來源。

### 8.2 Detector（推論 + 追蹤）

```python
results = model.track(
    source=frame,
    persist=True,              # 跨呼叫保留 tracker 狀態
    tracker="bytetrack.yaml",
    conf=0.25,
    iou=0.45,
    imgsz=640,
    device="cuda",
)
```

關鍵設計：
- `persist=True` 是 ByteTrack 跨幀 ID 一致性的核心
- conf 閾值偏低（0.25）以提高 Recall
- 包裝為穩定的 `DetectionResult[]` 介面，下游模組完全解耦於 Ultralytics 內部 API

### 8.3 SafetyZoneAnalyzer（核心安全邏輯）

#### RegionOfInterest
- 多邊形封裝
- 載入互動工具產出的 JSON 設定
- `cv2.pointPolygonTest` 提供點包含判定

#### 入侵判定：底盤中心點

平交道實務中，**車輛輪胎觸地點**（底盤中心）是判定是否「壓在軌道上」的最準確基準：

```python
chassis_point = (
    (xmin + xmax) / 2,      # X 軸中心
    ymax                     # Y 軸最大值（最靠近地面）
)
```

而非用 bbox 幾何中心（會把高聳的卡車車頂也視為入侵）。

#### PresenceTimer（狀態機）

```
(物件第一次入鏡)
       ↓
[INSIDE_SAFE]  ← 在 ROI 內計時中
       ↓ (停留 ≥ 5 秒)
[INSIDE_DANGER] ← 觸發警報事件（一次性）
       ↓ (物件離開 ROI 或消失 ≥ 3 秒)
(從狀態機字典刪除，防 OOM)
```

**OOM 防護**：超過 cleanup_threshold 未更新的 track_id 自動從狀態機字典移除，防止長時間運行記憶體膨脹。

### 8.4 AlertManager（渲染 + 派發）

#### 視覺輸出規範

| 狀態 | ROI 表現 | bbox 表現 |
|---|---|---|
| **NORMAL** | 綠色半透明 | 綠（外部）/ 黃（內部計時中）`[IN]` 標籤 |
| **ALERT** | **紅色閃爍**（兩色週期切換） | 加粗紅框 + `!! DANGER` 標籤 + 停留秒數 |

頂部狀態列：日期時間 + ALERT/NORMAL + 物件計數。

#### Observer 模式

`AlertManager` 提供 `subscribe(notifier)` 介面接收訂閱者：

```python
class BaseNotifier(ABC):
    @abstractmethod
    def on_alert(self, event: AlertEvent) -> None: ...
    def on_frame(self, frame: np.ndarray, state: AnalyzedState) -> None: ...
    def close(self) -> None: ...
```

子類包括 `EventStore`、`ClipRecorder`、`WebDashboard`，以及預留的 `WebhookNotifier`（未來串接實體告警設備）。

**關鍵設計**：訂閱者失敗隔離（一個拋例外不影響其他），關閉時採 LIFO 順序（後訂閱者通常依賴前訂閱者，後關閉前者才安全）。

---

## 9. 延伸功能

### 9.1 EventStore — SQLite 警報事件落地

- 結構化 schema：`(id, timestamp, track_id, class_name, duration_seconds, bbox, clip_path, camera_id)`
- WAL 模式避免多執行緒寫入鎖死
- 索引在 timestamp、camera_id 上加速查詢
- 對外查詢 API：`query_recent`, `query_by_timerange`, `query_by_id`

### 9.2 ClipRecorder — 事件前後片段錄影

- **環狀緩衝** (`collections.deque(maxlen=N)`)：始終保留最近 N 幀（pre-event）
- 事件觸發時：寫入緩衝 + 持續錄 post-event 秒數
- 重複防護：同 track_id 不重複開新檔
- 檔名格式：`clips/YYYY-MM-DD/HHMMSS_<class>_id<N>.mp4`
- 完成 callback：自動回填 `EventStore` 的 `clip_path` 欄位

### 9.3 WebDashboard — Web 監控介面

- FastAPI + Uvicorn 跑在獨立 Thread
- 端點：
  - `GET /` — HTML 監控頁
  - `GET /stream` — MJPEG 即時影像（`<img>` 直接顯示）
  - `GET /api/events?limit=N` — JSON 事件查詢
  - `GET /api/events/{id}/clip` — 串流剪輯下載
- 選 MJPEG 而非 WebSocket：相容性高、無需前端 JS

---

## 10. 開發方法論

### 10.1 AI 輔助敏捷開發

採「**架構大膽創新、細節謹慎實作**」原則：

| 階段 | 主導者 | 工具 |
|---|---|---|
| **架構設計** | 資深工程師 | 文件、圖表、API 介面草擬 |
| **單模組實作** | AI 輔助 | LLM 程式碼產生 + 工程師審查 |
| **單元測試** | 工程師指導 + AI 執行 | pytest |
| **整合測試** | 工程師主導 | 真實串流端到端驗證 |

### 10.2 模組-by-模組推進

避免一次性大批量產出，採用：

1. **單一函數粒度**：每次只請 AI 實作「一個模組的一個方法」
2. **嚴格單元測試指導**：先寫測試案例界定行為，再寫實作
3. **逐模組整合**：寫完即測，測完即整合，整合即驗證
4. **可重現的環境**：`environment.yml` 嚴格鎖定相依套件版本

### 10.3 Sprint 規劃範本

| Sprint | 任務 |
|---|---|
| Sprint 1 | 環境建置 + DatasetPreparer + 首批資料前處理 |
| Sprint 2 | ModelTrainer + 模型訓練 + 權重匯出 |
| Sprint 3 | VideoReader + Detector + 即時推論驗證 |
| Sprint 4 | SafetyZoneAnalyzer + AlertManager + 整合測試 |
| Sprint 5 | 延伸功能（EventStore + ClipRecorder + WebDashboard） |

---

## 11. 硬體需求

### 11.1 開發機建議規格

| 元件 | 最低 | 建議 |
|---|---|---|
| CPU | i5 / Ryzen 5 (8 cores) | i7-12700K 或同級 (12 cores+) |
| RAM | 16 GB | 32 GB+ |
| **GPU** | **RTX 3060 8 GB VRAM** | **RTX 3060 12 GB / 4060 / 4070** |
| 磁碟 | 500 GB SSD | 1 TB NVMe |
| 系統 | Windows 10+ / Linux | 任一 |

### 11.2 GPU 選擇考量

- **VRAM ≥ 8 GB**：能容納 YOLOv8m batch=16 訓練
- **CUDA Compute Capability ≥ 7.5**：支援 AMP（Tensor Cores）顯著加速
- 訓練 22K 影像 1 epoch 約 8-17 分鐘（RTX 3060），總訓練時間 10-25 小時（依 patience 早停）

### 11.3 部署機降級可能

正式部署時，可考慮：

- **邊緣裝置**（Jetson Orin、Hailo-8）：模型匯出為 TensorRT 引擎
- **CPU-only**：可運行但 FPS 降至 5-10（不建議即時應用）
- **雲端 GPU**：適合中央化多攝影機處理

---

## 12. PoC 驗收標準

| 類別 | 條件 | 驗證方式 |
|---|---|---|
| **功能性** | ROI 可由互動工具標繪並寫入設定檔 | 執行 `draw_roi.py` 確認輸出 JSON |
| **功能性** | 物件停留 >5 秒，系統 1 秒內轉換為紅色警報狀態 | 觀察 cv2 渲染畫面 |
| **功能性** | 警報事件 100% 寫入資料庫 | SQL 查詢比對 |
| **功能性** | 警報觸發 100% 產出剪輯（前 5s + 後 10s） | 檢視 clips 目錄 |
| **效能** | 1080p 串流上推論吞吐 ≥ 25 FPS | 計時測試 |
| **穩定度** | 連續運行 24 小時、模擬斷線 ≥ 5 次 | 長時間掛機 + 強制中斷 |
| **穩定度** | `tracking_states` 字典大小有界（OOM 防護有效） | 記憶體曲線分析 |

---

## 13. 風險管理

| 風險項目 | 影響度 | 發生機率 | 緩解策略 |
|---|---|---|---|
| 公開 CCTV 網路不穩 / 影像延遲 | 高 | 高 | VideoReader 強制丟幀機制 + 斷線重連 |
| 夜間光害誤判（強光 / 光暈） | 高 | 中 | 夜間資料配比 ≥30% + Albumentations 強光擴增 |
| OOM 記憶體洩漏（長時間運行） | 中 | 中 | PresenceTimer 嚴格清理過期 track |
| 預訓練類別偏差（如柵欄誤識為 train） | 中 | 高 | 在地手動標註明確排除背景結構 |
| 同名資料集重複 / 領域過擬合 | 中 | 中 | 合併前去重檢查、相似資料集擇一保留 |
| ClipRecorder 磁碟爆滿 | 中 | 低 | 設定保留策略（時間/容量上限）+ 監控告警 |
| SQLite 多執行緒寫入鎖死 | 中 | 低 | WAL 模式 + 寫入操作集中於單執行緒 |
| 模型訓練不收斂 / Loss NaN | 中 | 低 | Cosine annealing + 早停 + AMP 限制梯度爆炸 |

---

## 14. 未來擴展路徑

### 14.1 短期（PoC v1.x）

- **資料品質迭代**：補標延後資料、修正 bbox 邊界誤差
- **指標調優**：根據實戰回饋調整 confidence threshold、追蹤參數
- **介面強化**：WebDashboard 加 WebSocket 即時推送、加認證

### 14.2 中期（v2）

- **多攝影機融合**：擴充 SafetyZoneAnalyzer 接受多視角輸入，消除單視角死角
- **更大模型**：升級至 YOLOv8l 或 v8x，提升小物件偵測準確度
- **新增類別**：拆分 Bus 為獨立類別、新增 Animal、Debris 等
- **3D 場景理解**：結合多攝影機做空間座標轉換，準確判定軌道空間位置

### 14.3 長期（正式部署）

- **邊緣運算**：模型匯出 TensorRT 引擎，部署於工業級邊緣裝置
- **物聯網整合**：透過繼電器或行控中心 API，連動實體告警設備（閃光燈、無線電廣播）
- **持續學習**：實際部署收集的誤報/漏報案例自動回饋訓練流程
- **多場景擴展**：相同架構延伸至月台防墜、軌道邊坡入侵、隧道入侵等場景

---

## 附錄 A：類別映射範例

下表展示如何將不同來源資料集的類別命名統一映射至標準 6 類：

| 原始類別名稱（多種來源） | 統一映射 ID | 標準命名 |
|---|---|---|
| `train`, `Train` | 0 | Train |
| `person`, `Person`, `pedestrian`, `human` | 1 | Person |
| `motorcycle`, `motorbike`, `scooter` | 2 | Motorcycle |
| `car`, `cars`, `Car` | 3 | Car |
| `truck`, `bus`, `big truck`, `small bus`, `truck-l-`, etc. | 4 | Truck |
| `bicycle`, `bike`, `cyclist` | 5 | Bicycle |

---

## 附錄 B：典型推論延遲分解

在 RTX 3060 12GB 上實測：

| 階段 | 耗時 |
|---|---|
| 影像解碼（cv2） | < 1 ms |
| YOLO 推論 | 15-20 ms |
| ByteTrack 關聯 | 1-2 ms |
| SafetyZoneAnalyzer | < 1 ms |
| AlertManager 渲染 | 2-3 ms |
| 訂閱者派發 | < 1 ms |
| **總計** | **約 20-25 ms / 幀（40-50 FPS）** |

CCTV 串流通常為 5-15 FPS，推論吞吐遠超來源速率，系統不會是瓶頸。

---

*This document consolidates the original project planning materials into a single coherent design specification. It is intended as the canonical reference for the PoC architecture, decisions, and implementation guidelines.*
