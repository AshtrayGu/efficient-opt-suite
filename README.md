
# Efficient Optimization & Deployment (ONNX / TensorRT / Quantization)

This repository demonstrates, **step by step**, how to optimize and deploy multiple model families on a **single RTX 4090**:
- Stable Diffusion 1.5 submodules (CLIP Text Encoder, UNet, VAE)
- SAM (Segment Anything, ViT backbone)
- Small LLM (GPT‑2 small)

We integrate **ONNX export**, **ONNX Runtime**, **TensorRT (FP16/INT8)**, and **quantization** (PTQ, weight‑only bnb), and we produce **reproducible metrics** and **artifacts** (ONNX, TensorRT plans, calibration cache).

> No Docker required. All entrypoints are in `scripts/*.sh`.  
> This repo can be adapted into `efficient-diffusion-deploy` as a complete optimization journey.

---

## 1. Environment

```bash
# Python 3.10+ recommended
pip install -r requirements.txt

# Make sure TensorRT (10.x+) is installed from NVIDIA so that:
python -c "import tensorrt, pycuda.driver as cuda; print('TRT OK')"

# Optional (Linux) set library path if needed
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

Hardware: **single RTX 4090** (24GB). The configs, batch profiles, and calibration sizes are tuned for this card.

---

## 2. Prepare Data

```bash
bash scripts/prepare_data.sh
```
This will download **CIFAR‑10** (for quick image samples and TRT INT8 calibration) and **WikiText‑2** (for LLM quick checks).

---

## 3. Journeys (run end to end)

### 3.1 SD1.5 — Text Encoder (CLIP)
```bash
bash scripts/sd15_textenc_journey.sh
```
**What it does**
1. Baseline: generate a few images using SD1.5 (torch fp16) and save them under `results/artifacts/`
2. **Quantize** the CLIP text encoder (dynamic INT8 for Linear on CPU)
3. **Export to ONNX**, then run **ONNX Runtime (CUDA)**
4. Try **TensorRT FP16** (if operators are supported on your TRT build)
5. Save artifacts (ONNX/plan) & print latency

### 3.2 SD1.5 — UNet
```bash
bash scripts/sd15_unet_journey.sh
```
**What it does**
1. Export UNet forward path to ONNX (dynamic batch)
2. Build **TensorRT FP16** engine (profile min/opt/max = 1/2/4)
3. Build **TensorRT INT8** engine with **EntropyCalibrator2** (uses CIFAR‑10 samples by default)
4. Save engines & print latency

> Note: We export the core UNet conv path for engine build. Full diffusion graph export varies with diffusers/TRT versions; this repo keeps the path robust and comparable.

### 3.3 SAM (ViT backbone)
```bash
bash scripts/sam_journey.sh
```
**What it does**
1. Export SAM vision backbone to ONNX (dynamic batch)
2. Run **ONNX Runtime CUDA** benchmark
3. Try **TensorRT FP16** build (coverage may vary by TRT version)

### 3.4 Small LLM (GPT‑2 small)
```bash
bash scripts/llm_journey.sh
```
**What it does**
1. Load GPT‑2 small with **bitsandbytes 8‑bit** weight‑only quantization; measure generation latency
2. **Export ONNX** (decoder step) & run **ONNX Runtime CUDA** benchmark

> For production‑grade TRT on LLMs, use **TensorRT‑LLM**. We keep this repo portable on a single 4090, so LLM is measured with bnb + ORT.

---

## 4. Results & Reports

- **Artifacts**: `results/artifacts/` (ONNX files, TensorRT engines, calibration caches, baseline images)
- **Logs**: `results/logs/meta.json` (run metadata)
- **Reports**: `results/reports/` (CSV/Markdown tables; you can extend plotting easily)

Metrics include:
- Latency (avg ms over N runs), throughput (img/s), VRAM peak (optional), model size
- For diffusion, quality proxies like PSNR/SSIM/LPIPS can be added per prompt/seed

---

## 5. Reproducibility

- All parameters (random seeds, batch size profiles, image sizes, steps) are defined in `configs/`
- ONNX is exported with **dynamic batch** and **onnxsim** simplification
- TensorRT engines are built with **dynamic optimization profiles** tuned for 4090
- INT8 calibration uses CIFAR‑10 samples; replace with domain data for best quality

---

## 6. Known Notes

- SAM / ViT & LLM operators in TensorRT can vary by version. ORT CUDA path is robust; TRT FP16 is attempted where coverage permits.
- The UNet export path in this repo exports latent + timestep + encoder hidden states for a faithful conditioned UNet forward. For full diffusion graph deployment, consider the latest diffusers export utilities or pipeline‑level exporters with tight version pinning.

---

## 7. License
MIT
