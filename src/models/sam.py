
import torch
from transformers import SamModel, SamProcessor

def load_sam(model_id="facebook/sam-vit-base"):
    processor = SamProcessor.from_pretrained(model_id)
    model = SamModel.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, processor, device
