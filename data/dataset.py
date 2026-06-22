"""NYU Depth v2 (40-class) dataset for RGB / RGB-D semantic segmentation.

Expected folder layout (see README for how to produce it):

    data/nyuv2/
        train/
            rgb/    0001.png ...    # RGB images
            depth/  0001.png ...    # depth maps (16-bit PNG, millimetres)
            label/  0001.png ...    # labels: 0 = void, 1..40 = the 40 NYUv2 classes
        test/
            rgb/  depth/  label/

LABEL CONVENTION ASSUMED: 0 = void/unlabeled, 1..40 = classes.
We remap classes 1..40 -> 0..39 and void 0 -> IGNORE_INDEX.
==> VERIFY this against YOUR download with the sanity check at the bottom
    (run it and look at the printed unique label values).
"""
import os
import sys
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

# make `import config` work whether run as a module or as a script
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


class NYUv2(Dataset):
    def __init__(self, split="train", img_size=config.IMG_SIZE,
                 use_depth=config.USE_DEPTH, augment=None):
        self.root = config.DATA_ROOT / split
        self.img_size = img_size                  # (H, W)
        self.use_depth = use_depth
        # augment only on train unless overridden
        self.augment = (split == "train") if augment is None else augment

        self.rgb_paths = sorted((self.root / "rgb").glob("*"))
        assert len(self.rgb_paths) > 0, f"No images found in {self.root / 'rgb'}"

    def __len__(self):
        return len(self.rgb_paths)

    def _paths(self, idx):
        rgb_p = self.rgb_paths[idx]
        stem = rgb_p.stem
        depth_p = self.root / "depth" / f"{stem}.png"
        label_p = self.root / "label" / f"{stem}.png"
        return rgb_p, depth_p, label_p

    def __getitem__(self, idx):
        rgb_p, depth_p, label_p = self._paths(idx)
        H, W = self.img_size

        rgb = Image.open(rgb_p).convert("RGB")
        label = Image.open(label_p)                                   # single channel
        depth = Image.open(depth_p) if self.use_depth else None

        # ---- resize: BILINEAR for images/depth, NEAREST for labels (never interpolate labels!) ----
        rgb = TF.resize(rgb, [H, W], interpolation=TF.InterpolationMode.BILINEAR)
        label = TF.resize(label, [H, W], interpolation=TF.InterpolationMode.NEAREST)
        if depth is not None:
            depth = TF.resize(depth, [H, W], interpolation=TF.InterpolationMode.BILINEAR)

        # ---- joint geometric augmentation (random horizontal flip) ----
        if self.augment and random.random() < 0.5:
            rgb = TF.hflip(rgb)
            label = TF.hflip(label)
            if depth is not None:
                depth = TF.hflip(depth)

        # ---- RGB -> normalised tensor (ImageNet stats, since encoders are ImageNet-pretrained) ----
        rgb = TF.to_tensor(rgb)                                       # [3,H,W] in [0,1]
        rgb = TF.normalize(rgb, IMAGENET_MEAN, IMAGENET_STD)

        # ---- labels -> long tensor, remapped ----
        label = torch.from_numpy(np.array(label, dtype=np.int64))     # [H,W]
        label = label - 1                                             # 1..40 -> 0..39
        label[label == -1] = config.IGNORE_INDEX                      # void(0) -> ignore

        sample = {"rgb": rgb, "label": label}

        if depth is not None:
            depth = torch.from_numpy(np.array(depth, dtype=np.float32))   # [H,W] in mm
            depth = (depth / 1000.0) / config.DEPTH_MAX                   # mm -> m -> ~[0,1]
            depth = depth.clamp(0.0, 1.0).unsqueeze(0)                    # [1,H,W]
            sample["depth"] = depth
            sample["rgbd"] = torch.cat([rgb, depth], dim=0)              # [4,H,W] early fusion

        return sample


if __name__ == "__main__":
    # Sanity check — from the repo root run:  python -m data.dataset
    ds = NYUv2(split="train", use_depth=True)
    print(f"train samples: {len(ds)}")
    s = ds[0]
    print("rgb:  ", tuple(s["rgb"].shape), s["rgb"].dtype)
    print("label:", tuple(s["label"].shape), s["label"].dtype)
    uniq = torch.unique(s["label"])
    print("label unique values:", uniq.tolist())
    print("  -> expect a subset of 0..39 plus", config.IGNORE_INDEX, "(void).")
    print("  -> if you see values like 1..40 instead, your data uses a different")
    print("     convention; tell me and we adjust the remap.")
    if "rgbd" in s:
        print("rgbd: ", tuple(s["rgbd"].shape), "(depth range:",
              f"{s['depth'].min():.3f}..{s['depth'].max():.3f})")
