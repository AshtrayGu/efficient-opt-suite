
import torch, os
from onnxsim import simplify
import onnx

def export_onnx(model, dummy, onnx_path, opset=17, dynamic_batch=True, input_name='input', output_name='output'):
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    dyn = {input_name: {0: 'batch'}, output_name: {0: 'batch'}} if dynamic_batch else None
    torch.onnx.export(model.eval(), dummy, onnx_path, input_names=[input_name], output_names=[output_name], opset_version=opset, dynamic_axes=dyn, do_constant_folding=True)
    m = onnx.load(onnx_path); sm, ok = simplify(m); assert ok, "onnx-simplify failed"; onnx.save(sm, onnx_path)
    return onnx_path
