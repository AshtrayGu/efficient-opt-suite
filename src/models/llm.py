
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def load_gpt2_small(bnb8=False, bnb4=False, device_map="auto"):
    qc=None
    if bnb4:
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    elif bnb8:
        qc = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForCausalLM.from_pretrained("gpt2", quantization_config=qc, device_map=device_map, torch_dtype=torch.float16 if (bnb8 or bnb4) else None)
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    return model, tok
