
import torch, torch.nn as nn

def apply_dynamic_int8_linear(module: nn.Module):
    # Dynamic quantization for Linear layers (CPU path). For GPU, prefer TRT INT8.
    qmodel = torch.quantization.quantize_dynamic(module, {nn.Linear}, dtype=torch.qint8)
    return qmodel
