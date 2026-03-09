#!/usr/bin/env bash
set -e
echo "[1/3] Export UNet forward to ONNX (dynamic batch)"
python - <<'PY'
import torch
from torch import nn
from src.models.sd15 import load_sd15, get_unet, get_text_encoder, get_tokenizer
from src.export.to_onnx import export_onnx

pipe = load_sd15(fp16=True)
unet = get_unet(pipe).eval()
text_enc = get_text_encoder(pipe).eval()
tok = get_tokenizer(pipe)
device = next(unet.parameters()).device

toks = tok(["a photo"] * 2, padding='max_length', max_length=77, truncation=True, return_tensors='pt').input_ids.to(device)
with torch.no_grad():
    encoder_hidden_states = text_enc(toks)[0]
latent = torch.randn(2, 4, 64, 64, device=device)
timestep = torch.tensor([1, 1], dtype=torch.long, device=device)

class UNetWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, latent, timestep, encoder_hidden_states):
        return self.m(latent, timestep, encoder_hidden_states).sample

wrapped = UNetWrap(unet).eval()
onnx_path = "results/artifacts/sd15_unet_fp16.onnx"
export_onnx(
    wrapped,
    (latent, timestep, encoder_hidden_states),
    onnx_path,
    opset=17,
    dynamic_batch=True,
    input_name=['latent', 'timestep', 'encoder_hidden_states'],
    output_name='out',
)
print("Saved:", onnx_path)
PY

echo "[2/3] Build TensorRT FP16 engine (1/2/4)"
python - <<'PY'
from src.runtimes.trt_build import build_trt

engine = build_trt(
    "results/artifacts/sd15_unet_fp16.onnx",
    "results/artifacts/sd15_unet_fp16.plan",
    precision='fp16',
    input_profiles={
        'latent': ((1, 4, 64, 64), (2, 4, 64, 64), (4, 4, 64, 64)),
        'timestep': ((1,), (2,), (4,)),
        'encoder_hidden_states': ((1, 77, 768), (2, 77, 768), (4, 77, 768)),
    },
)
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
    engine = build_trt(
        "results/artifacts/sd15_unet_fp16.onnx",
        "results/artifacts/sd15_unet_int8.plan",
        precision='int8',
        profile=(1, 2, 4),
        input_hw=(4, 64, 64),
        calibrator_loader=loader,
        calib_cache="results/artifacts/sd15_unet_calib.cache",
        input_profiles={
            'latent': ((1, 4, 64, 64), (2, 4, 64, 64), (4, 4, 64, 64)),
            'timestep': ((1,), (2,), (4,)),
            'encoder_hidden_states': ((1, 77, 768), (2, 77, 768), (4, 77, 768)),
        },
    )
    print("INT8 Engine:", engine)
except Exception as e:
    print("INT8 build failed:", e)
PY
