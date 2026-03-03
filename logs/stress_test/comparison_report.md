# Stress Test Comparison Report
*Generated via `scripts/stress_test.py` at 6 & 8 Workers, 500 Requests*

## 1. Context
This report compares the performance of three different architectural setups running an identical load (500 randomized inpainting requests generated from 71 base images). 

- **Arch A (New): `feature/cppBackendServer`**
  - **Pipeline**: FastAPI Gateway -> Triton gRPC -> `lama_ensemble` (C++ `image_preprocessor` + `lama_pytorch`).
  - **Port**: `8090`
- **Arch B (Baseline): `main`**
  - **Pipeline**: FastAPI Gateway (Python OpenCV/Numpy Pre-processing) -> Triton gRPC -> `lama_pytorch`.
  - **Port**: `8090`
- **Reference: IOPaint**
  - **Pipeline**: Standard IOPaint server (No Triton, pure Python/PyTorch inference loop).
  - **Port**: `8080`

## 2. Benchmark Results

### Concurrency Level: 8 Workers (Max Load)

| Metric | Arch A (`feature` - C++) | Arch B (`main` - Python) | Reference (`IOPaint`) |
| :--- | :--- | :--- | :--- |
| **Throughput (RPS)** | **4.10 req/s** | 3.85 req/s | 2.05 req/s |
| **P50 Latency (ms)** | **1880 ms** | 2019 ms | 4039 ms |
| **P99 Latency (ms)** | **3245 ms** | 6453 ms | 4592 ms |
| **CPU Utilization (Avg)** | **10.1%** | 10.6% | 46.3% |
| **GPU Utilization (Avg)** | **97.1%** | 91.0% | 42.2% |
| **GPU VRAM Max** | **7.11 GB** | 10.40 GB | 7.75 GB |

### Concurrency Level: 6 Workers (Moderate Load)

| Metric | Arch A (`feature` - C++) | Arch B (`main` - Python) | Reference (`IOPaint`) |
| :--- | :--- | :--- | :--- |
| **Throughput (RPS)** | **3.84 req/s** | 3.82 req/s | 1.65 req/s |
| **P50 Latency (ms)** | **1424 ms** | 1434 ms | 3711 ms |
| **P99 Latency (ms)** | **4074 ms** | 5104 ms | 4167 ms |
| **CPU Utilization (Avg)** | **10.6%** | 11.2% | 35.5% |
| **GPU Utilization (Avg)** | **91.2%** | 90.7% | 35.2% |
| **GPU VRAM Max** | **8.72 GB** | 11.78 GB | 9.39 GB |

## 3. Conclusion & Key Takeaways

1. **VRAM Optimization (The True Hero)**: Across both 6 and 8 workers, the C++ ensemble backend consistently saves **~3+ GB of VRAM** compared to the Python `main` branch. Python Numpy and FastAPI create massive GC (Garbage Collection) memory spikes when dealing with batched tensors in memory. By doing this in C++ directly inside Triton, memory usage is completely flattened.
2. **Tail Latency Stability**: The P99 tail latency (the worst 1% of requests) is radically improved by the C++ backend. In the `main` branch under 8 workers, P99 jumped to 6.4s, while C++ kept it clamped at ~3.2s. This means users won't experience random long wait times during high-traffic bursts.
3. **Queue Behavior (6 vs 8 Workers)**: At 6 workers, Triton's Dynamic Batching (which prefers sizes 1, 4, 8) handles the load smoothly by batching `4 + 2` requests. Both Python and C++ handle this easily (~3.8 RPS vs IOPaint's 1.65). At 8 workers, the load matches the maximum preferred batch size (`8`), which maximizes throughput (4.10 RPS).
4. **IOPaint's Bottleneck**: In both 6 and 8 worker scenarios, IOPaint's GPU utilization hovers around 35-42%. Without Triton's efficient dynamic batching and overlapping compute, it simply cannot process requests as fast, regardless of the worker thread count pushing it.
