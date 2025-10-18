
#!/usr/bin/env bash
set -e
echo "[1/3] Export UNet forward to ONNX (dynamic batch)"
python - <<'PY'
import torch
from src.models.sd15 import load_sd15, get_unet
from src.export.to_onnx import export_onnx
pipe = load_sd15(fp16=True)
unet = get_unet(pipe).eval()
dummy = torch.randn(2,4,64,64).to(next(unet.parameters()).device)
onnx_path = "results/artifacts/sd15_unet_fp16.onnx"
export_onnx(unet, dummy, onnx_path, opset=17, dynamic_batch=True, input_name='latent', output_name='out')
print("Saved:", onnx_path)
PY

echo "[2/3] Build TensorRT FP16 engine (1/2/4)"
python - <<'PY'
from src.runtimes.trt_build import build_trt
engine = build_trt("results/artifacts/sd15_unet_fp16.onnx", "results/artifacts/sd15_unet_fp16.plan", precision='fp16', profile=(1,2,4), input_hw=(4,64,64))
print("Engine:", engine)
PY

echo "[3/3] Build TensorRT INT8 engine with calibration (CIFAR-10)"
python - <<'PY'
import torchvision, torchvision.transforms as T
from torch.utils.data import DataLoader
from src.runtimes.trt_build import build_trt
tf = T.Compose([T.Resize((64,64)), T.ToTensor(), T.Normalize([0.5]*3,[0.5]*3)])
ds = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=tf)
loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
try:
    engine = build_trt("results/artifacts/sd15_unet_fp16.onnx", "results/artifacts/sd15_unet_int8.plan", precision='int8', profile=(1,2,4), input_hw=(4,64,64), calibrator_loader=loader, calib_cache="results/artifacts/sd15_unet_calib.cache")
    print("INT8 Engine:", engine)
except Exception as e:
    print("INT8 build failed:", e)
PY
