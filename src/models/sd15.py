
import torch
from diffusers import StableDiffusionPipeline

def load_sd15(fp16=True):
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if fp16 and torch.cuda.is_available() else torch.float32
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    return pipe

def get_text_encoder(pipe):
    return pipe.text_encoder

def get_tokenizer(pipe):
    return pipe.tokenizer

def get_unet(pipe):
    return pipe.unet

def get_vae(pipe):
    return pipe.vae
