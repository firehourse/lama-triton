"""FastAPI Gateway for lama-triton inference service (ONNX Optimized).

Provides two inpainting endpoints:
- ``POST /api/v1/inpaint``            — IOPaint-compatible; Gateway handles 512x512 Resizing.
- ``POST /api/v1/inpaint/preprocessed`` — caller supplies pre-processed tensors.
"""

import asyncio
import base64
import os
import time
import threading

import cv2
import numpy as np
import tritonclient.grpc as grpcclient
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from gateway.app.core.image_processing import (
    decode_base64_to_image,
    decode_base64_to_mask,
    post_process,
    pre_process,
)
from gateway.app.schemas.iopaint_schema import InpaintRequest, PreprocessedInpaintRequest

app = FastAPI(title="Lama-Triton Gateway", version="2.1.0")

# Triton configuration
TRITON_URL = os.getenv("TRITON_URL", "localhost:8001")
MODEL_NAME = os.getenv("TRITON_MODEL_NAME", "lama_onnx")

# Thread-local Triton clients
_thread_local = threading.local()


def _get_triton_client() -> grpcclient.InferenceServerClient:
    """Return the thread-local Triton gRPC client, creating it if needed."""
    if not hasattr(_thread_local, "client"):
        _thread_local.client = grpcclient.InferenceServerClient(url=TRITON_URL)
    return _thread_local.client


def _blocking_triton_infer(
    img_tensor: np.ndarray,
    mask_tensor: np.ndarray,
) -> np.ndarray:
    """Send a synchronous inference request to Triton."""
    client = _get_triton_client()

    inputs = [
        grpcclient.InferInput("image", img_tensor.shape, "FP32"),
        grpcclient.InferInput("mask", mask_tensor.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(img_tensor)
    inputs[1].set_data_from_numpy(mask_tensor)

    outputs = [grpcclient.InferRequestedOutput("output")]
    response = client.infer(MODEL_NAME, inputs, outputs=outputs)
    return response.as_numpy("output")


def _encode_result_to_base64(result_bgr: np.ndarray) -> str:
    """Encode a BGR image array to a base64 PNG string."""
    _, buffer = cv2.imencode(".png", result_bgr)
    return base64.b64encode(buffer).decode("utf-8")


async def _run_inference(
    img_tensor: np.ndarray,
    mask_tensor: np.ndarray,
    original_shape: tuple[int, int],
    request: Request,
) -> Response:
    """Shared inference pipeline."""
    if await request.is_disconnected():
        return Response(status_code=499)

    try:
        output_tensor = await asyncio.to_thread(
            _blocking_triton_infer, img_tensor, mask_tensor
        )
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={"error": f"Triton inference failed: {exc}"},
        )

    if await request.is_disconnected():
        return Response(status_code=499)

    result_bgr = await asyncio.to_thread(post_process, output_tensor, original_shape)
    result_b64 = await asyncio.to_thread(_encode_result_to_base64, result_bgr)

    return Response(content=result_b64, media_type="text/plain")


@app.post("/api/v1/inpaint")
async def inpaint(req: InpaintRequest, request: Request) -> Response:
    """IOPaint-compatible inpainting endpoint."""
    t_start = time.monotonic()

    image_np = await asyncio.to_thread(decode_base64_to_image, req.image)
    mask_np = await asyncio.to_thread(decode_base64_to_mask, req.mask)

    # pre_process now handles fixed 512x512 resizing
    img_tensor, mask_tensor, original_shape = await asyncio.to_thread(pre_process, image_np, mask_np)

    response = await _run_inference(img_tensor, mask_tensor, original_shape, request)

    elapsed_ms = (time.monotonic() - t_start) * 1000
    response.headers["X-Inference-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


@app.post("/api/v1/inpaint/preprocessed")
async def inpaint_preprocessed(req: PreprocessedInpaintRequest, request: Request) -> Response:
    """Pre-processed inpainting endpoint."""
    t_start = time.monotonic()

    img_bytes = base64.b64decode(req.image_tensor_b64)
    mask_bytes = base64.b64decode(req.mask_tensor_b64)

    img_tensor = np.frombuffer(
        img_bytes, dtype=np.float32).reshape(req.image_shape)
    mask_tensor = np.frombuffer(
        mask_bytes, dtype=np.float32).reshape(req.mask_shape)

    img_tensor = np.ascontiguousarray(img_tensor)
    mask_tensor = np.ascontiguousarray(mask_tensor)

    original_shape = (req.original_height, req.original_width)

    response = await _run_inference(img_tensor, mask_tensor, original_shape, request)

    elapsed_ms = (time.monotonic() - t_start) * 1000
    response.headers["X-Inference-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    try:
        client = _get_triton_client()
        live = client.is_server_live()
        ready = client.is_server_ready()
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": str(exc)},
        )
    return {
        "status": "ok" if (live and ready) else "degraded",
        "backend_ready": ready,
    }


@app.get("/")
async def root() -> dict:
    """Service info."""
    return {"service": "lama-triton Gateway", "version": "2.1.0"}
