import os
import torch
import onnx
from onnxsim import simplify


def _normalize_inputs(dummy, input_name):
    if isinstance(dummy, (tuple, list)):
        args = tuple(dummy)
        if isinstance(input_name, (list, tuple)):
            names = list(input_name)
        else:
            names = [f"{input_name}_{i}" for i in range(len(args))]
    else:
        args = (dummy,)
        names = [input_name] if isinstance(input_name, str) else list(input_name)

    if len(args) != len(names):
        raise ValueError("dummy input count must match input_name count")
    return args, names


def export_onnx(
    model,
    dummy,
    onnx_path,
    opset=17,
    dynamic_batch=True,
    input_name='input',
    output_name='output',
    dynamic_axes=None,
):
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    args, input_names = _normalize_inputs(dummy, input_name)
    output_names = [output_name] if isinstance(output_name, str) else list(output_name)

    dyn = dynamic_axes
    if dyn is None and dynamic_batch:
        dyn = {name: {0: 'batch'} for name in input_names}
        dyn.update({name: {0: 'batch'} for name in output_names})

    torch.onnx.export(
        model.eval(),
        args,
        onnx_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        dynamic_axes=dyn,
        do_constant_folding=True,
    )

    m = onnx.load(onnx_path)
    sm, ok = simplify(m)
    assert ok, 'onnx-simplify failed'
    onnx.save(sm, onnx_path)
    return onnx_path
