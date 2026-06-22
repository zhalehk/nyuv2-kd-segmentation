"""One-time converter: official NYU Depth v2 labeled .mat -> our PNG folder layout.

Needs two extra packages just for this script:  pip install h5py scipy

INPUTS (download first):
  1. nyu_depth_v2_labeled.mat   (~2.8 GB)  -- official NYU page:
        https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html
  2. nyuv2_40class_mapping.mat  (maps the 894 raw classes -> 40, 0 = void)
  3. nyuv2_splits.mat           (trainNdxs / testNdxs, 1-indexed into the 1449)
        both small -- from the tum-vision/fusenet repo, data/ folder

OUTPUT (matches data/dataset.py exactly):
  data/nyuv2/train/{rgb,depth,label}/   (~795 images)
  data/nyuv2/test/{rgb,depth,label}/    (~654 images)
  label PNGs: 0 = void, 1..40 = classes

RUN:
  python convert_nyu.py \
      --mat path/to/nyu_depth_v2_labeled.mat \
      --mapping path/to/nyuv2_40class_mapping.mat \
      --splits path/to/nyuv2_splits.mat

NOTE: the .mat is v7.3 (HDF5) and MATLAB is column-major, so h5py returns the
axes reversed. This script prints every array shape on the first run -- if the
saved RGB looks rotated/mirrored, the transpose lines are the thing to tweak.
Paste me the printed shapes and we fix it in one line.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import h5py
import scipy.io as sio
from tqdm import tqdm


def load_mapping(path):
    m = sio.loadmat(path)
    for k, v in m.items():
        if k.startswith("__"):
            continue
        arr = np.array(v).squeeze()
        if arr.ndim == 1 and arr.size in (894, 895):
            print(f"[mapping] using key '{k}', length {arr.size}, "
                  f"max class {int(arr.max())}")
            return arr.astype(np.int64)
    raise ValueError(f"No length-894 mapping array found. keys={list(m.keys())}")


def load_splits(path):
    m = sio.loadmat(path)
    # Auto-detect keys and normalize indices if needed
    keys = [k for k in m.keys() if not k.startswith("__")]
    print(f"[splits] keys={keys}; ", end="")

    # Try common key names
    train_key = None
    test_key = None
    for k in ['trainval', 'train', 'trainNdxs']:
        if k in m:
            train_key = k
            break
    for k in ['test', 'testNdxs']:
        if k in m:
            test_key = k
            break

    if train_key is None or test_key is None:
        raise ValueError(f"Could not find train/test keys in {keys}")

    train = np.array(m[train_key]).squeeze().astype(np.int64)
    test = np.array(m[test_key]).squeeze().astype(np.int64)

    print(f"using train='{train_key}' ({train.size}, expect 795), "
          f"test='{test_key}' ({test.size}, expect 654)")

    # Check if indices need normalization (they're 1-indexed in the .mat file)
    # If they're > 1449, they likely have an offset
    if train.max() > 1449 or test.max() > 1449:
        offset = train.min() - 1
        print(f"[splits] detected index offset {offset} -> normalising indices to 1-based")
        train = train - offset
        test = test - offset

    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", default="data/nyuv2")
    args = ap.parse_args()

    out = Path(args.out)
    for split in ("train", "test"):
        for sub in ("rgb", "depth", "label"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)

    mapping = load_mapping(args.mapping)              # raw class c (1..894) -> 0..40
    lut = np.zeros(895, dtype=np.int64)               # index 0 (unlabeled) stays 0 (void)
    lut[1:1 + mapping.size] = mapping

    train_ndx, test_ndx = load_splits(args.splits)
    split_of = {int(i): "train" for i in train_ndx}
    split_of.update({int(i): "test" for i in test_ndx})

    # Print index ranges for verification
    all_idx = np.concatenate([train_ndx, test_ndx])
    print(f"[splits] index range (normalised): train {train_ndx.min()}..{train_ndx.max()}, "
          f"test {test_ndx.min()}..{test_ndx.max()}  (must be within 1..1449)")

    with h5py.File(args.mat, "r") as f:
        print("[mat] keys:", list(f.keys()))
        images, depths, labels = f["images"], f["depths"], f["labels"]
        print("[mat] images", images.shape, "| depths", depths.shape,
              "| labels", labels.shape)
        n = images.shape[0]

        counts = {"train": 0, "test": 0}
        for i in tqdm(range(n), desc="converting"):
            idx1 = i + 1                              # 1-indexed to match splits
            split = split_of.get(idx1)
            if split is None:
                continue

            # HDF5 returns axes reversed vs MATLAB -> transpose to (H, W, C)
            rgb = np.transpose(np.array(images[i]), (2, 1, 0)).astype(np.uint8)   # (480,640,3)
            d = np.transpose(np.array(depths[i]), (1, 0))                          # (480,640) metres
            lab = np.transpose(np.array(labels[i]), (1, 0)).astype(np.int64)       # (480,640) 0..894

            d_mm = np.clip(d * 1000.0, 0, 65535).astype(np.uint16)                 # metres -> mm
            lab40 = lut[lab].astype(np.uint8)                                      # 0=void, 1..40

            stem = f"{idx1:04d}"
            Image.fromarray(rgb).save(out / split / "rgb" / f"{stem}.png")
            Image.fromarray(d_mm).save(out / split / "depth" / f"{stem}.png")
            Image.fromarray(lab40).save(out / split / "label" / f"{stem}.png")
            counts[split] += 1

    print("DONE:", counts, "(expect train=795, test=654)")
    print("label values written: 0 (void) + 1..40 (classes)")
    print("next:  python -m data.dataset   # sanity-check the loader")


if __name__ == "__main__":
    main()
