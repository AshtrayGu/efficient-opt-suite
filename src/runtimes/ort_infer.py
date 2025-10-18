
import onnxruntime as ort, numpy as np, time

def bench_ort(onnx_path, batch_np, runs=100, warmup=10, provider='CUDA'):
    providers = ["CUDAExecutionProvider"] if provider=='CUDA' else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    for _ in range(warmup):
        sess.run([out_name], {in_name: batch_np})
    times=[]
    for _ in range(runs):
        t0=time.time(); sess.run([out_name], {in_name: batch_np}); times.append((time.time()-t0)*1000.0)
    return sum(times)/len(times)
