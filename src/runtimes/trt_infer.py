
import numpy as np, time, tensorrt as trt

def run_trt(engine_path, batch_np, runs=100, warmup=10):
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
    with open(engine_path, 'rb') as f, trt.Runtime(trt.Logger(trt.Logger.ERROR)) as rt:
        engine = rt.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    # Assume fixed IO 0 is input; set shape for dynamic batch
    ctx.set_binding_shape(0, batch_np.shape)

    # Allocate buffers
    inputs=[]; outputs=[]; bindings=[]
    stream = cuda.Stream()
    for i in range(engine.num_bindings):
        dtype = np.dtype(trt.nptype(engine.get_binding_dtype(i)))
        shape = ctx.get_binding_shape(i)
        size = int(np.prod(shape)) * dtype.itemsize
        dmem = cuda.mem_alloc(size)
        bindings.append(int(dmem))
        if engine.binding_is_input(i): inputs.append(dmem)
        else: outputs.append(dmem)

    # warmup
    for _ in range(warmup):
        cuda.memcpy_htod(inputs[0], batch_np)
        ctx.execute_v2(bindings)

    times=[]
    for _ in range(runs):
        t0=time.time()
        cuda.memcpy_htod(inputs[0], batch_np)
        ctx.execute_v2(bindings)
        times.append((time.time()-t0)*1000.0)
    return sum(times)/len(times)
