
#!/usr/bin/env bash
set -e
echo "[1] GPT-2 small with bitsandbytes (8-bit) generation latency"
python - <<'PY'
import time, torch
from transformers import set_seed
from src.models.llm import load_gpt2_small
set_seed(1337)
model, tok = load_gpt2_small(bnb8=True)
prompt="Hello from a single 4090!"
inputs = tok([prompt], return_tensors="pt").to(model.device)
# warmup
for _ in range(5): _ = model.generate(**inputs, max_new_tokens=32)
times=[]
for _ in range(20):
    t0=time.time(); _ = model.generate(**inputs, max_new_tokens=32); 
    if torch.cuda.is_available(): torch.cuda.synchronize()
    times.append((time.time()-t0)*1000.0)
print("bnb8 avg_ms:", sum(times)/len(times))
PY

echo "[2] Export ONNX (decoder step) and run ORT CUDA"
python - <<'PY'
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.export.to_onnx import export_onnx
from src.runtimes.ort_infer import bench_ort
m = AutoModelForCausalLM.from_pretrained("gpt2").eval()
t = AutoTokenizer.from_pretrained("gpt2")
dummy = torch.randint(0, 50257, (1,128))
onnx_path = "results/artifacts/gpt2_small.onnx"
export_onnx(m, dummy, onnx_path, opset=17, dynamic_batch=True, input_name='tokens', output_name='logits')
batch_np = np.random.randint(0, 50257, (1,128)).astype('int64')
try:
    ms = bench_ort(onnx_path, batch_np, runs=10, warmup=3, provider='CUDA')
    print("ORT CUDA avg_ms:", ms)
except Exception as e:
    print("ORT path warning:", e)
PY
