# High-Performance Image Inpainting System (v2.1 ONNX Optimized)

本系統是基於 **FastAPI Gateway** 與 **NVIDIA Triton (ONNX Runtime)** 構建的高效能影像修補 (Inpainting) 服務。專為極致推理速度與低資源消耗而設計，是 `IOPaint` 在生產環境下的高效能替代方案。

## 🏆 效能突破 (v2.1)
與原始 `IOPaint` 相比，本架構實現了：
- **6.4 倍加速**: P50 延遲從 1.54s 降至 **240ms**。
- **73% CPU 節省**: 併發處理時 CPU 負載穩定在 **8-10%** 左右。
- **1000 次高併發壓測**: 8-Worker 併發下保持 100% 成功率。

## 🚀 快速啟動

### 1. 啟動服務
本專案已整合自動化權重下載機制，一鍵啟動即可。
```bash
docker-compose up --build -d
```
*首次啟動會自動從 HuggingFace 下載 199MB 的 ONNX 模型權重。*

- **API Gateway**: http://localhost:8090
- **Inference Engine**: http://localhost:8001 (gRPC) / 8000 (HTTP)

### 2. 驗證服務
```bash
# 檢查推理引擎就緒狀態
curl http://localhost:8000/v2/health/ready

# 檢查 ONNX 模型載入情況
curl http://localhost:8000/v2/models/lama_onnx
```

---

## 🛠️ 系統架構與設計

### 核心組件職責
- **FastAPI Gateway**: 系統接入層。採用非同步設計，負責 Base64 解碼與 **512x512 Resize 預處理**。這種「固定尺寸」策略確保了 GPU batching 的最高效率與顯存穩定性。
- **Triton ONNX Backend**: 核心推理引擎。使用 ONNX Runtime (CUDA 加速) 執行 LaMa 模型，並針對高併發環境優化了 Intra-op 線程分配，有效壓低 CPU 負載。
- **Post-processing**: 使用高效的 `Cubic` 演算法將 512x512 修復結果還原回原始解析度，確保修復邊緣平滑且不佔用過多 CPU。

詳細設計說明請參閱: [architecture.md](./architecture.md)

---

## 📦 專案結構

```text
lama-triton/
├── gateway/                 # FastAPI 應用網關層
│   ├── app/
│   │   ├── core/            # 影像 Resize 與 Tensor 轉換邏輯
│   │   ├── schemas/         # IOPaint 相容 Schema
│   │   └── main.py          # API 進入點 (預設調用 lama_onnx)
│   └── Dockerfile
├── models/                  # Triton 模型倉庫 (Model Repository)
│   └── lama_onnx/           # ONNX 模型配置與權重
│       ├── config.pbtxt     # ORT 優化參數 (執行緒與 GPU 加速)
│       └── 1/               # 模型版本目錄
├── scripts/                 # 測試與效能分析工具
│   ├── benchmark.py         # 併發效能測試
│   └── export_onnx_results.py # 批次品質驗收腳本
├── docker-compose.yml       # 容器編排 (包含模型自動下載服務)
├── architecture.md          # 最新技術架構文件 (v2.1)
└── pyproject.toml           # Python 環境依賴 (onnxruntime-gpu)
```

---

## 💎 技術亮點

1. **固定尺寸推理 (Fixed 512x512)**:
   解決了 Inpainting 在不同解析度下 GPU 效能抖動的問題。透過統一 Resize，極大化 Triton 的 Dynamic Batching 效果，讓 8 人併發處理如同 1 人般順暢。

2. **ONNX Runtime 深度優化**:
   捨棄重型 PyTorch 框架，改用專為推理設計的 ONNX Runtime。透過精確控制 `intra_op_num_threads` 與 `execution_mode`，徹底解決了高併發時的 CPU 爭搶問題。

3. **低開銷解析度還原**:
   採用 `cv2.INTER_CUBIC` 代替 `LANCZOS4` 進行後處理縮放，在肉眼無感的畫質調整下，節省了近 30% 的處理時間。

4. **一鍵自動化部署**:
   無需手動準備權重，`model-setup` 服務會自動處理所有依賴下載，真正做到 Deploy-and-Run。

---
**維護備註**: 如果需要更高解析度的極限品質，可考慮在 Gateway 層實作 Crop-and-Paste 策略，但目前 512 Resize 方案已能滿足 90% 以上的業務場景。
