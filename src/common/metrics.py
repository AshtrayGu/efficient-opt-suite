
import time, torch, numpy as np
from contextlib import nullcontext
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def latency_ms(fn, warmup=10, runs=100):
    for _ in range(warmup): fn()
    times=[]
    for _ in range(runs):
        t0=time.time(); fn()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        times.append((time.time()-t0)*1000.0)
    return float(np.mean(times))

def tensor_img_metrics(img_ref, img_out):
    # tensors [H,W,3] in [0,1]
    ref = (img_ref.detach().cpu().numpy()*255).astype(np.uint8)
    out = (img_out.detach().cpu().numpy()*255).astype(np.uint8)
    p = psnr(ref, out, data_range=255)
    s = ssim(ref, out, channel_axis=2, data_range=255)
    return {'psnr': float(p), 'ssim': float(s)}
