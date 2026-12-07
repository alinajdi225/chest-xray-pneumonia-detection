"""Classify chest X-ray images as NORMAL or PNEUMONIA with the trained ResNet-50.

Usage:
    python predict.py path/to/xray.jpeg [more images ...] [--threshold 0.5] [--cpu]

The trained weights are downloaded automatically from the GitHub release
the first time the script runs (about 94 MB) and stored in models/.

For educational and research purposes only. This is not a medical device.
"""
import argparse
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import v2 as T

WEIGHTS_URL = ("https://github.com/alinajdi225/chest-xray-pneumonia-detection/"
               "releases/download/v1.0/resnet50_transfer.pt")
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / "resnet50_transfer.pt"

# Threshold chosen on the validation set as the highest one that keeps recall >= 98%
# (notebook section 7.4). Pass --threshold 0.5 to use the default cut-off instead.
DEFAULT_THRESHOLD = 0.3375

CLASSES = ["NORMAL", "PNEUMONIA"]
CACHE_SIZE, IMG_SIZE = 256, 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build_model() -> nn.Module:
    """Same architecture as in the notebook: ResNet-50 with a single-logit head."""
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 1))
    return model


def download_weights(url: str, dest: Path) -> None:
    """Download to a temporary file first, so an interrupted download never leaves a broken weights file."""
    try:  # certifi's CA bundle avoids SSL errors on systems with an incomplete certificate store
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    print(f"Downloading trained weights (~94 MB) to {dest} ...", file=sys.stderr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, context=context) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    tmp.replace(dest)


def load_model(weights_path: Path, device: torch.device) -> nn.Module:
    if not weights_path.exists():
        download_weights(WEIGHTS_URL, weights_path)
    model = build_model()
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def preprocess(path: Path) -> torch.Tensor:
    """Exactly the evaluation pipeline of the notebook: grayscale -> 256x256 -> 224x224 -> 3 channels -> normalise."""
    img = Image.open(path)
    img.draft("L", (CACHE_SIZE, CACHE_SIZE))  # fast JPEG down-scaling (no-op for other formats)
    img = img.convert("L").resize((CACHE_SIZE, CACHE_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(img, dtype=np.uint8)).unsqueeze(0)  # (1, 256, 256) uint8
    x = T.Resize((IMG_SIZE, IMG_SIZE), antialias=True)(x)
    x = T.ToDtype(torch.float32, scale=True)(x)
    x = x.expand(3, -1, -1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.unsqueeze(0)  # (1, 3, 224, 224)


@torch.no_grad()
def predict(model: nn.Module, path: Path, device: torch.device) -> float:
    """Returns the predicted probability of pneumonia."""
    return torch.sigmoid(model(preprocess(path).to(device))).item()


def main():
    parser = argparse.ArgumentParser(description="Classify chest X-rays as NORMAL or PNEUMONIA.")
    parser.add_argument("images", nargs="+", type=Path, help="image file(s) to classify")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"probability above which an image is called PNEUMONIA (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="path to the model weights")
    parser.add_argument("--cpu", action="store_true", help="run on the CPU even if a GPU is available")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = load_model(args.weights, device)

    for path in args.images:
        if not path.is_file():
            print(f"{path}: file not found", file=sys.stderr)
            continue
        p = predict(model, path, device)
        label = CLASSES[int(p >= args.threshold)]
        print(f"{path}: {label}  (P(pneumonia) = {p:.3f}, threshold = {args.threshold:.3f})")


if __name__ == "__main__":
    main()
