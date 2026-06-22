"""Central configuration for the indoor RGB-D knowledge-distillation segmentation project.

Everything tunable lives here so experiments stay reproducible and the rest of the
code never hard-codes a hyper-parameter. Defaults are chosen to fit an 8GB RTX 4060.

Input modality: RGB-D (4-channel early fusion) for ALL models — teacher and student.
"""
from pathlib import Path

# ---- Paths ----
DATA_ROOT = Path("data/nyuv2")         # expects train/ and test/ subfolders (see README)
CKPT_DIR  = Path("checkpoints")
LOG_DIR   = Path("logs")

# ---- Dataset ----
NUM_CLASSES  = 40
IGNORE_INDEX = 255                     # void/unlabeled pixels: excluded from loss AND metrics
IMG_SIZE     = (240, 320)              # (H, W) — half of NYU's 480x640 to fit 8GB; raise if memory allows

# ---- Input modality: RGB-D everywhere ----
USE_DEPTH    = True                    # True -> depth concatenated as a 4th channel (early fusion)
IN_CHANNELS  = 4 if USE_DEPTH else 3   # pass this to the model's in_channels
DEPTH_MAX    = 10.0                    # metres; used to normalise depth into ~[0, 1]

# ---- Training (recipe follows RTSeg) ----
BATCH_SIZE   = 8                       # 8 for the RN18 student; drop to 2-4 for RN50/RN101 teacher
NUM_WORKERS  = 4
LR           = 1e-4                    # Adam
WEIGHT_DECAY = 5e-4
EPOCHS       = 100                   # small dataset -> more epochs; tune with the val curve
USE_AMP      = True                    # mixed precision — essential on 8GB
GRAD_CLIP    = 10.0                    # gradient-norm clip — tames late-training loss spikes

# ---- Knowledge Distillation ----
KD_TEMPERATURE = 4.0                   # T  (sweep: 1, 2, 4, 8)
KD_ALPHA       = 0.5                   # weight on hard (weighted-CE) vs soft (KD) loss (sweep: 0.3, 0.5, 0.7)

# ---- Reproducibility ----
SEED = 42