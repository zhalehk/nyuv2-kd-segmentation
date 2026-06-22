"""Median-frequency-balancing class weights for weighted cross-entropy.

NYU-40 is heavily imbalanced (wall/floor/ceiling dominate). Following the RTSeg/SegNet
recipe, we weight each class by  median(freq) / freq_c , where freq_c is the pixel
frequency of class c within the images that contain it. Computed once, then cached.
"""
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

import config


def compute_class_weights(dataset, num_classes=None, ignore_index=None, cache=None):
    num_classes = config.NUM_CLASSES if num_classes is None else num_classes
    ignore_index = config.IGNORE_INDEX if ignore_index is None else ignore_index
    cache = Path(cache) if cache is not None else (config.CKPT_DIR / "class_weights.npy")

    if cache.exists():
        return torch.tensor(np.load(cache), dtype=torch.float32)

    pixel_count = np.zeros(num_classes, dtype=np.float64)   # pixels of class c
    image_total = np.zeros(num_classes, dtype=np.float64)   # valid pixels in images containing c
    for i in tqdm(range(len(dataset)), desc="class weights"):
        label = dataset[i]["label"].numpy()
        valid = label != ignore_index
        n_valid = int(valid.sum())
        for c in np.unique(label[valid]):
            c = int(c)
            if 0 <= c < num_classes:
                pixel_count[c] += int((label == c).sum())
                image_total[c] += n_valid

    freq = pixel_count / np.maximum(image_total, 1.0)
    med = np.median(freq[freq > 0])
    weights = np.where(freq > 0, med / freq, 0.0)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, weights)
    print(f"[class weights] computed and cached to {cache}")
    return torch.tensor(weights, dtype=torch.float32)
