
import yaml, os, json, random, torch, numpy as np
from datetime import datetime

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def log_meta(out_dir: str, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    meta = dict(meta)
    meta['timestamp'] = datetime.utcnow().isoformat()+"Z"
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
