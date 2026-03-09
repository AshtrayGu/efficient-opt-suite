#!/usr/bin/env bash
set -e
echo "[1/4] Baseline image generation with SD1.5 (torch fp16)"
python - <<'PY'
import os
from src.models.sd15 import load_sd15
from src.common.config import set_seed, log_meta

set_seed(1337)
pipe = load_sd15(fp16=True)
prompts = ["a photo of a black-bone chicken in a farm, high detail, 4k", "a macro photo of a flower, bokeh, 4k"]
os.makedirs("results/artifacts", exist_ok=True)
outs = []
for i, p in enumerate(prompts):
    img = pipe(p, num_inference_steps=20).images[0]
    path = f"results/artifacts/sd15_baseline_{i}.png"
    img.save(path)
    outs.append(path)
log_meta("results/logs", {"journey": "sd15_textenc", "step": "baseline", "images": outs})
print("Saved baseline images:", outs)
PY

echo "[2/4] Quantize CLIP Text Encoder (dynamic int8 Linear) and export to ONNX"
python - <<'PY'
from src.models.sd15 import load_sd15, get_text_encoder, get_tokenizer
from src.quant.ptq_linear import apply_dynamic_int8_linear
from src.export.to_onnx import export_onnx

pipe = load_sd15(fp16=False)
text_enc = get_text_encoder(pipe).cpu().eval()
tok = get_tokenizer(pipe)
qtext = apply_dynamic_int8_linear(text_enc)

dummy = tok(["test prompt"] * 16, padding='max_length', max_length=77, truncation=True, return_tensors='pt').input_ids
onnx_path = "results/artifacts/sd15_textenc_int8.onnx"
export_onnx(qtext, dummy, onnx_path, opset=17, dynamic_batch=True, input_name='input_ids', output_name='last_hidden_state')
print("Saved:", onnx_path)
PY

echo "[3/4] ONNX Runtime CUDA benchmark"
python - <<'PY'
import numpy as np
from src.runtimes.ort_infer import bench_ort

batch_np = np.random.randint(0, 49408, (16, 77), dtype=np.int64)
ms = bench_ort("results/artifacts/sd15_textenc_int8.onnx", batch_np, runs=50, warmup=10, provider='CUDA')
print("ORT avg_ms:", ms)
PY

echo "[4/4] Try TensorRT FP16 for text encoder if supported"
python - <<'PY'
import numpy as np
from src.runtimes.trt_build import build_trt
from src.runtimes.trt_infer import run_trt

try:
    onnx_path = "results/artifacts/sd15_textenc_int8.onnx"
    engine = "results/artifacts/sd15_textenc_fp16.plan"
    build_trt(
        onnx_path,
        engine,
        precision='fp16',
        input_profiles={
            'input_ids': ((1, 77), (16, 77), (64, 77)),
        },
    )
    batch_np = np.random.randint(0, 49408, (16, 77), dtype=np.int64)
    ms = run_trt(engine, batch_np, runs=50, warmup=10)
    print("TRT FP16 avg_ms:", ms)
except Exception as e:
    print("TRT path not available:", e)
PY
