import os
import tensorrt as trt
from src.quant.trt_calibrator import EntropyCalibrator


def _legacy_profile_to_shape(profile, input_hw):
    c, h, w = input_hw
    bmin, bopt, bmax = profile
    return (bmin, c, h, w), (bopt, c, h, w), (bmax, c, h, w)


def build_trt(
    onnx_path,
    engine_path,
    precision='fp16',
    max_workspace_gb=8,
    profile=(1, 16, 64),
    input_hw=(3, 224, 224),
    calibrator_loader=None,
    calib_cache=None,
    input_profiles=None,
):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError('ONNX parse failed')

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(max_workspace_gb * (1 << 30)))

    prof = builder.create_optimization_profile()
    if input_profiles is None:
        min_shape, opt_shape, max_shape = _legacy_profile_to_shape(profile, input_hw)
        input_tensor = network.get_input(0)
        prof.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
    else:
        for i in range(network.num_inputs):
            input_tensor = network.get_input(i)
            if input_tensor.name not in input_profiles:
                raise ValueError(f'missing optimization profile for input: {input_tensor.name}')
            min_shape, opt_shape, max_shape = input_profiles[input_tensor.name]
            prof.set_shape(input_tensor.name, tuple(min_shape), tuple(opt_shape), tuple(max_shape))
    config.add_optimization_profile(prof)

    if precision == 'fp16':
        if not builder.platform_has_fast_fp16:
            print('Warning: fast FP16 not available')
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == 'int8':
        if not builder.platform_has_fast_int8:
            print('Warning: fast INT8 not available')
        config.set_flag(trt.BuilderFlag.INT8)
        assert calibrator_loader is not None and calib_cache is not None, 'INT8 requires calibrator loader and cache path'
        if input_profiles is None:
            c, h, w = input_hw
        else:
            first_input = network.get_input(0)
            c, h, w = tuple(input_profiles[first_input.name][1][1:4])
        calib = EntropyCalibrator(calibrator_loader, calib_cache, (c, h, w))
        config.int8_calibrator = calib

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with builder.build_serialized_network(network, config) as plan:
        with open(engine_path, 'wb') as f:
            f.write(plan)
    return engine_path
