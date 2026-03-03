# High-Performance Inference Architecture Blueprint

本文旨在規劃針對大型影像模型優化的特化推理架構，作為 `IOPaint` 在高並發請求下的高效能替代方案，徹底解決現有系統在使用 `IOPaint` 時常見的 GPU 利用率瓶頸與任務排隊積壓問題。

## 1. 系統目標 (System Objectives)
*   **Drop-in Replacement**: 100% 兼容現有 `IOPaint` 的 `/api/v1/inpaint` 介面，業務端無需修改代碼即可切換。
*   **High Throughput**: 透過動態批次處理 (Dynamic Batching) 與非同步排程，消化海量併發任務。
*   **GPU Maximization**: 將影像前處理下沉至 C++ 層，打破 Python GIL 限制，提升 GPU 計算單元的活躍度。
*   **Decoupled Architecture**: 隔離 API 路由連接層與重型推理計算層，避免互相阻塞。

## 2. 系統架構圖 (High-Level Architecture)

```mermaid
graph TD
    subgraph "Client"
        PHP[PHP Workers * 6]
        TB[image-toolbox]
    end

    subgraph "Inference Server"
        subgraph "FastAPI Gateway"
            API["/api/v1/inpaint"]
            PREAPI["/api/v1/inpaint/preprocessed"]
        end

        subgraph "Triton Ensemble Pipeline"
            subgraph "C++ Preprocessing Backend"
                Pre["OpenCV Decode → Pad → Normalize → NCHW"]
            end
            
            subgraph "Inference Backend (PyTorch)"
                Batcher[Dynamic Batch Allocator]
                Instance1[LaMa Model Instance]
            end
        end

        API -->|"Raw Bytes (gRPC)"| Pre
        PREAPI -->|Direct Tensors| Batcher
        Pre -->|Processed Tensors| Batcher
        Batcher --> Instance1
    end

    TB -->|"HTTP (Base64)"| API & PREAPI
```

## 3. 核心組件設計 (Component Details)

### 3.1 FastAPI Gateway
*   **非同步 I/O (Async I/O)**: 使用 Python asyncio + uvicorn 處理高併發連線，Gateway 僅負責 Base64 解碼與 gRPC 協議轉換，不進行重量級矩陣運算。
*   **Ghost Task Prevention**: 偵測 HTTP 連線中斷，即時取消對應的推理請求，避免無效計算浪費 GPU 資源。
*   **IOPaint 兼容層**: 完整兼容 IOPaint 的 API 格式，業務端零修改遷移。

### 3.2 C++ Preprocessing Backend (Triton Custom Backend)
*   **硬體級加速**: 以 C++ 搭配 OpenCV 直接完成影像解碼、Padding (Mod 8)、Normalization (FP32) 與 HWC→NCHW 轉換，避免 Python GIL 瓶頸。
*   **Response 安全管理**: Execute 層統一管理 Response 生命週期，確保任何處理路徑（成功、失敗、異常）都正確釋放資源，杜絕記憶體洩漏。
*   **輸入邊界檢查**: 對 Triton STRING 格式的 4-byte 長度前綴進行完整驗證，防止惡意或損毀的輸入導致 Buffer Overflow。
*   **Ensemble Pipeline**: 透過 Triton Ensemble 模型，將預處理與推理串接為單一原子操作 (Atomic Operation)，極大化流水線效率。

## 4. 效能對比與優勢總結

針對 6-Worker 並發任務的 200 張真實測試基準（對比 `IOPaint`）：

| 評估指標 | **本架構方案** | **IOPaint (基準)** | 改善幅度 |
|------|:-----------------:|:-----------:|:-----------:|
| **P50 延遲 (中位數)** | **~1.54s** | ~3.93s | **🏆 快約 2.55 倍** |
| **P99 長尾延遲** | **~1.59s** | ~4.04s | 快約 2.5 倍 |
| **CPU 系統佔用** | **~7.5%** | ~32.2% | **顯著降低 76%** |

透過 **C++ 預處理下沉**、**動態合批調度**與**端點非同步化**架構，本方案成功在運算資源消耗大幅降低的前提下，將並發任務的吞吐量提升至 IOPaint 的兩倍以上，並從根本上解決了 IOPaint 單執行緒序列化堵塞所導致的長尾延遲 (Long-tail latency) 異常。

## 5. 模組分離結構 (System Layout)

```text
/
├── gateway/                 # FastAPI 非同步 Gateway
│   ├── app/
│   │   ├── core/            # 影像後處理邏輯
│   │   ├── schemas/         # API Schema 定義
│   │   └── main.py          # 路由與 Triton gRPC Client
│   └── Dockerfile
├── triton_backends/         # 自定義 C++ Backends
│   └── image_processing/    # OpenCV-based 預處理
│       ├── src/
│       │   ├── model.cc             # Triton Backend 主邏輯
│       │   └── image_preprocessor.h # 預處理演算法
│       └── CMakeLists.txt
├── models/                  # Triton 模型倉庫 (Ensemble + PyTorch)
│   ├── lama_ensemble/       # 組合模型配置
│   ├── lama_pytorch/        # 核心推理權重
│   └── image_preprocessor/  # C++ Backend 模型配置
├── Dockerfile.triton        # 多階段建置 (C++ 編譯 + Runtime)
└── docker-compose.yml       # 容器編排
```

## 6. 資源配置策略 (Resource Strategy)
*   **Gateway Node**: 配置專屬 vCPU 以提供高頻率的異步 I/O，Gateway 層 CPU 負載極低（僅 Base64 解碼與 gRPC 封裝）。
*   **Inference Engine**: 需要保留足夠的系統記憶體作為 Shared Memory Buffer（加速進程間通訊），並將 VRAM 高效切割提供給並行模型實例。C++ 預處理共用同一 Triton 進程，無額外的進程間通訊開銷。

---
**設計備註**: 此架構將原本 `IOPaint` 的「阻塞序列化」處理模式，徹底轉化為「流水線全非同步」模型，確保吞吐量的最大化而無需更換硬體設備。
