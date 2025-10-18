
#!/usr/bin/env bash
set -e
python - <<'PY'
import torchvision, torchvision.transforms as T
_ = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=T.ToTensor())
_ = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=T.ToTensor())
print("CIFAR-10 prepared at ./data")

from datasets import load_dataset
_ = load_dataset("wikitext", "wikitext-2-raw-v1")
print("Wikitext-2 prepared in HF cache")
PY
