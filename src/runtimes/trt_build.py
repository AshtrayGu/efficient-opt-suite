
import os
import tensorrt as trt
from src.quant.trt_calibrator import EntropyCalibrator

def build_trt(onnx_path, engine_path, precision='fp16', max_workspace_gb=8, profile=(1,16,64), input_hw=(3,224,224), calibrator_loader=None, calib_cache=None):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(max_workspace_gb*(1<<30)))

    prof = builder.create_optimization_profile()
    C,H,W = input_hw
    bmin,bopt,bmax = profile
    in_tensor = network.get_input(0)
    prof.set_shape(in_tensor.name, (bmin,C,H,W), (bopt,C,H,W), (bmax,C,H,W))
    config.add_optimization_profile(prof)

    if precision=='fp16':
        if not builder.platform_has_fast_fp16: print("Warning: fast FP16 not available")
        config.set_flag(trt.BuilderFlag.FP16)
    if precision=='int8':
        if not builder.platform_has_fast_int8: print("Warning: fast INT8 not available")
        config.set_flag(trt.BuilderFlag.INT8)
        assert calibrator_loader is not None and calib_cache is not None, "INT8 requires calibrator loader and cache path"
        calib = EntropyCalibrator(calibrator_loader, calib_cache, (C,H,W))
        config.int8_calibrator = calib

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with builder.build_serialized_network(network, config) as plan:
        with open(engine_path, 'wb') as f:
            f.write(plan)
    return engine_path
