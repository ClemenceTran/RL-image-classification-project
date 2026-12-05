"""Glue between Part 1 (scene_classifier) and the RL environment (env.py)."""
from pathlib import Path

import numpy as np
import torch

from scene_classifier.data import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD
from scene_classifier.model import load_classifier

_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def make_classify(checkpoint="outputs/baseline/best.pt", device=None):
    """Return classify(crop uint8 224x224x3) -> np.ndarray of 6 probabilities."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(checkpoint, device)

    @torch.no_grad()
    def classify(crop: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = ((x - _MEAN) / _STD).to(device)
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()

    return classify


def build_samples(split_dir):
    """List of (image_path, label_index), label order = CLASS_NAMES."""
    split_dir = Path(split_dir)
    if not (split_dir / CLASS_NAMES[0]).is_dir() and (split_dir / split_dir.name).is_dir():
        split_dir = split_dir / split_dir.name
    samples = []
    for idx, name in enumerate(CLASS_NAMES):
        for p in sorted((split_dir / name).glob("*.jpg")):
            samples.append((str(p), idx))
    return samples


if __name__ == "__main__":
    from env import RegionSelectionEnv

    classify = make_classify()
    samples = build_samples("data/intel/seg_test")
    print(len(samples), "test images")

    env = RegionSelectionEnv(samples, classify, termination="since_best", seed=0)
    obs, info = env.reset(seed=0)
    print("start", info)
    for a in [1, 3, 4, 4, 0, 5]:
        obs, r, term, trunc, info = env.step(a)
        print(a, round(r, 3), info["window"], "correct:", info["correct"])
        if term or trunc:
            break
