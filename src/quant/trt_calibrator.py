
import numpy as np
import tensorrt as trt

class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, loader, cache_file, input_shape):
        super().__init__()
        self.loader = loader
        self.cache_file = cache_file
        self.input_shape = input_shape
        self.data_iter = iter(loader)
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
        self.cuda = cuda
        self.device_input = cuda.mem_alloc(int(np.prod((loader.batch_size, *input_shape))*np.float32().nbytes))

    def get_batch_size(self):
        return self.loader.batch_size

    def get_batch(self, names):
        try:
            imgs, _ = next(self.data_iter)
        except StopIteration:
            return None
        arr = imgs.contiguous().numpy().astype(np.float32)
        self.cuda.memcpy_htod(self.device_input, arr)
        return [int(self.device_input)]

    def read_calibration_cache(self):
        try:
            with open(self.cache_file, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
