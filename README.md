# High-Performance Image Inpainting System

本系統基於非同步 Gateway 與原生 C++ 推理引擎構建的高效能影像修補 (Inpainting) 服務。專為解決高並發請求下，使用 `IOPaint` 時常見的 GPU 利用率瓶頸與任務排隊積壓問題而設計。

## 快速啟動

### 1. 啟動服務
本專案已整合自動化權重下載機制與容器編排，一鍵啟動即可。

```bash
docker-compose up --build -d
```

- **API Gateway**: http://localhost:8090
- **Inference Engine**: http://localhost:8001 (gRPC) / 8000 (HTTP)

### 2. 驗證服務
```bash
# 檢查推理引擎就緒狀態
curl http://localhost:8000/v2/health/ready

# 檢查模型載入情況
curl http://localhost:8000/v2/models/lama_ensemble
```

---

## 系統架構與設計

### 核心組件職責
- **FastAPI Gateway**: 系統接入與協調層。採用非同步 (Asynchronous I/O) 設計，負責接收請求、Base64 解碼，並透過 gRPC 將原始圖片 bytes 送入 Triton Ensemble Pipeline。具備「連線中斷監控」機制，防止客戶端異常斷線後持續佔用 GPU 算力。
- **C++ Preprocessing Backend**: 自定義 Triton Backend，使用 OpenCV 在 C++ 層完成影像解碼、Padding (Mod 8)、Normalization 與 HWC→NCHW 轉換，避免 Python GIL 瓶頸。
- **Triton Ensemble Pipeline**: 將 C++ 預處理與 PyTorch 推理串接為單一原子操作，由 Triton 的 Dynamic Batching 自動合批調度。
- **Post-processing**: Gateway 將推理結果張量還原、裁切回原始解析度，並進行通道轉換輸出。

詳細設計說明請參閱: [architecture.md](./architecture.md)

---

## API 端點說明

### 影像修補 (Inpainting)

| Method | Endpoint                    | Description                                      |
| :----- | :-------------------------- | :----------------------------------------------- |
| POST   | /api/v1/inpaint             | 100% 兼容 `IOPaint` 格式，Gateway 負責 Base64 解碼後交由 C++ Backend 做完整前處理 |
| POST   | /api/v1/inpaint/preprocessed| 進階端點。接受序列化 Tensor Bytes，跳過前處理以轉移 CPU 開銷 |

---

## 技術亮點與實作細節

1. **C++ Preprocessing Backend**:
   自定義 Triton Backend 以 C++/OpenCV 完成影像前處理，徹底避免 Python GIL 限制。透過 Triton Ensemble 模型與推理階段串接為單一 Pipeline，確保資料零拷貝流轉。

2. **Dynamic Batching (動態合批)**:
   自動收集微秒級時間窗內的請求並組成大矩陣執行。在 6 併發條件下，P50 延遲與 `IOPaint` 相比降低約 60% 以上，整體吞吐量提升 2.5 倍。

3. **全非同步與微服務解耦**:
   Gateway 僅負責排程與數據搬移，模型權重與推論負載完全由獨立 Engine 承載。單節點 Gateway 可處理大量併發不會發生 Thread Pool Starvation。

4. **效能監控與優化**:
   - **CPU 優化**: 將影像解碼與前處理下沉至 C++ 層，整機 CPU 消耗較 `IOPaint` 降低 **75%**。
   - **Ghost Task Prevention**: 偵測 HTTP Disconnect，即時中止無效推理任務。

詳細測試數據請參閱: [PERFORMANCE.md](./PERFORMANCE.md)

---

## 專案結構

```
lama-triton/
├── gateway/                 # FastAPI 應用網關層
│   ├── app/
│   │   ├── core/            # 影像後處理引擎
│   │   ├── schemas/         # 接口資料結構
│   │   └── main.py          # API 進入點
│   └── Dockerfile
├── triton_backends/         # 自定義 C++ Triton Backends
│   └── image_processing/    # OpenCV-based 影像預處理
│       ├── src/
│       │   ├── model.cc             # Triton Backend 主邏輯
│       │   └── image_preprocessor.h # 預處理核心演算法
│       └── CMakeLists.txt
├── models/                  # Triton 模型倉庫 (Model Repository)
│   ├── lama_ensemble/       # Ensemble 組合模型 (C++ Preproc → PyTorch)
│   ├── lama_pytorch/        # 核心推理模型
│   │   ├── config.pbtxt
│   │   └── 1/
│   └── image_preprocessor/  # C++ Backend 模型配置
├── scripts/                 # 測試與效能分析工具
│   ├── benchmark.py         # 6-Worker 並發壓測
│   └── stress_test.py       # 大規模壓力測試
├── docker-compose.yml       # 容器編排
├── Dockerfile.triton        # Triton Engine 多階段建置 (含 C++ 編譯)
├── architecture.md          # 技術架構文件
└── PERFORMANCE.md           # 效能測試報告
```
