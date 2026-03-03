# High-Performance ONNX Inference Architecture Blueprint (v2.1)

本文旨在規劃針對 LaMa 模型深度優化的 **ONNX 推理架構**。透過將原有的 PyTorch 模型轉換為專屬 ONNX 格式，並結合高效的 Python 預處理策略，本架構在維持高品質修復效果的同時，大幅降低了推理延遲與系統資源佔用。

## 1. 系統目標 (System Objectives)
*   **Extreme Speed**: 透過 ONNX Runtime (CUDA 加速) 與固定尺寸推理 (512x512)，實現低於 250ms 的單次推理延遲，較原版 IOPaint 提升 6 倍以上吞吐量。
*   **CPU Efficiency**: 透過優化 OpenCV 縮放算法 (Linear/Cubic) 與限制 Triton 線程數，將高併發下的 CPU 負載壓低至 10% 以下。
*   **Simplified Stack**: 移除複雜的 C++ 自定義 Backend，回歸純淨的 Python Gateway + Triton ONNX 組合，極大化維護效率。
*   **Auto-Deployment**: 整合權重自動下載邏輯，實現一鍵部署 (Zero-config deployment)。

## 2. 系統架構圖 (High-Level Architecture)

```mermaid
graph TD
    subgraph "Client Layer"
        TB[image-toolbox / Frontend]
    end

    subgraph "Lama-Triton Service (v2.1)"
        subgraph "FastAPI Gateway (Python)"
            API["/api/v1/inpaint"]
            PRE["Pre-process: Resize 512 + Normalization"]
            POST["Post-process: Cubic Resize Recovery"]
        end

        subgraph "Triton Inference Server"
            subgraph "ONNX Runtime Backend"
                CUDA[CUDA Execution Provider]
                Model[LaMa ONNX Model: Fixed 512x512]
            end
        end

        API --> PRE
        PRE -->|"FP32 Tensors (gRPC)"| CUDA
        CUDA --> Model
        Model -->|"Output Tensor"| POST
    end

    TB -->|"HTTP (Base64)"| API
```

## 3. 核心設計說明 (Core Design)

### 3.1 影像處理管線 (Image Pipeline)
*   **固定尺寸推理 (Fixed Inference)**: 無論輸入圖尺寸多大，統一在 Gateway 層使用 `cv2.INTER_LINEAR` 縮放至 512x512。這確保了 GPU 顯存佔用恆定且推理時間極度穩定。
*   **解析度還原 (Resolution Recovery)**: 利用 `cv2.INTER_CUBIC` 將修復後的 512 區域還原至原始解析度。此算法在保持修復邊緣平滑度的同時，避免了 `LANCZOS4` 帶來的巨大 CPU 開銷。

### 3.2 ONNX 推理引擎
*   **CUDA 加速**: 啟用 `gpu_execution_accelerator` 並固定使用單一 GPU Instance，消除動態內存分配帶來的抖動。
*   **線程優化**: 設置 `intra_op_num_threads: 1` 與 `ORT_SEQUENTIAL` 模式。在高併發場景下，這能防止多個 Request 瘋狂爭搶 CPU 資源，確保系統整體響應速度。

## 4. 效能基準對比 (Benchmarks)

針對 8-Worker 極限併發任務 (1000 次請求) 的測試結果：

| 評估指標 | **ONNX 方案 (v2.1)** | **IOPaint (基準)** | 改善幅度 |
|------|:-----------------:|:-----------:|:-----------:|
| **P50 延遲 (單請求)** | **~240ms** | ~1.54s | **🏆 快 6.4 倍** |
| **8 併發 P50 延遲** | **~780ms** | ~3.93s | **🏆 快 5.0 倍** |
| **P95 長尾延遲** | **~1.24s** | ~4.04s | 快 3.2 倍 |
| **CPU 系統佔用** | **~8.5%** | ~32.2% | **降低 73%** |
| **成功率 (Stability)** | **100%** | - | 極度穩定 |

## 5. 專案目錄結構 (Project Layout)

```text
/
├── gateway/                 # FastAPI 異步 Gateway
│   ├── app/
│   │   ├── core/            # 影像 Resize 與 Tensor 轉換邏輯
│   │   ├── schemas/         # IOPaint 相容 Schema
│   │   └── main.py          # 固定調用 lama_onnx 模型
│   └── Dockerfile
├── models/                  # Triton 模型倉庫 (純淨版)
│   └── lama_onnx/           # ONNX 模型配置與權重 (199MB)
│       ├── 1/
│       │   └── model.onnx   # 核心推理權重
│       └── config.pbtxt     # ORT 優化配置
├── docker-compose.yml       # 包含自動下載權重的 model-setup 服務
└── pyproject.toml           # 包含 onnxruntime-gpu 依賴
```

## 6. 資源配置策略 (Resource Strategy)
*   **GPU VRAM**: 由於採用 512x512 固定尺寸，單一實例僅需約 2GB VRAM。
*   **CPU**: 透過算法優化，即使在 8 併發滿載下，CPU 使用率仍可維持在 10% 左右，適合部署於 CPU 核心數較少的邊緣計算節點。

---
**設計備註**: v2.1 版本標誌著從「複雜 C++ 結構」向「極簡高效 ONNX 結構」的成功轉型。這不僅提升了速度，更大幅簡化了開發與部署的複雜度。
