#!/usr/bin/env bash
set -e
echo "[1] Export SAM vision backbone to ONNX and run ORT CUDA"
python - <<'PY'
import torch, numpy as np
from src.models.sam import load_sam
from src.export.to_onnx import export_onnx
from src.runtimes.ort_infer import bench_ort

model, _, device = load_sam("facebook/sam-vit-base")
vision = model.vision_encoder.eval()
dummy = torch.randn(1, 3, 1024, 1024).to(device)
onnx_path = "results/artifacts/sam_vit_base_vision.onnx"
export_onnx(vision, dummy, onnx_path, opset=17, dynamic_batch=True, input_name='pixel_values', output_name='image_embeddings')
batch_np = np.random.randn(1, 3, 1024, 1024).astype('float32')
ms = bench_ort(onnx_path, batch_np, runs=20, warmup=5, provider='CUDA')
print("SAM Vision ORT CUDA avg_ms:", ms)
PY

echo "[2] Try TensorRT FP16"
python - <<'PY'
from src.runtimes.trt_build import build_trt
from src.runtimes.trt_infer import run_trt
import numpy as np

try:
    engine = build_trt(
        "results/artifacts/sam_vit_base_vision.onnx",
        "results/artifacts/sam_vit_base_vision_fp16.plan",
        precision='fp16',
        input_profiles={'pixel_values': ((1, 3, 1024, 1024), (1, 3, 1024, 1024), (2, 3, 1024, 1024))},
    )
    batch_np = np.random.randn(1, 3, 1024, 1024).astype('float32')
    ms = run_trt(engine, batch_np, runs=10, warmup=3)
    print("SAM TRT FP16 avg_ms:", ms)
except Exception as e:
    print("SAM TRT build not available:", e)
PY
