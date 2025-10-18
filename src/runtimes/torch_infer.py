
import torch, time
from contextlib import nullcontext

def bench_model(model, batch, runs=100, warmup=10, use_fp16=False):
    device = next(model.parameters()).device if len(list(model.parameters()))>0 else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    amp_ctx = torch.cuda.amp.autocast if (use_fp16 and device.type=='cuda') else nullcontext
    with torch.no_grad():
        for _ in range(warmup):
            with amp_ctx():
                _ = model(batch)
    times=[]
    with torch.no_grad():
        for _ in range(runs):
            t0=time.time()
            with amp_ctx():
                _ = model(batch)
            if device.type=='cuda': torch.cuda.synchronize()
            times.append((time.time()-t0)*1000.0)
    return sum(times)/len(times)
