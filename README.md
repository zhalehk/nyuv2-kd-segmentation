# Efficient Indoor RGB-D Semantic Segmentation via Knowledge Distillation

**Course project — Computer Vision & Deep Learning (Università di Verona)**

> *How small can an indoor segmentation model get before it breaks — and can knowledge
> distillation plus depth buy back the accuracy it loses?*

A high-capacity **teacher** (U-Net + ResNet-50 / ResNet-101) is distilled into a lightweight
**student** (U-Net + ResNet-18) on **NYU Depth v2 (40 classes)**. We measure how much accuracy
the student recovers from distillation, whether **depth (RGB-D)** helps, and how a **stronger
teacher** affects the student (capacity-gap question). Everything is reported on an
**accuracy-vs-efficiency** trade-off (mIoU vs params / GFLOPs / FPS).

## Setup (local, VS Code, RTX 4060 8GB)

1. Create an environment:
   ```bash
   conda create -n nyukd python=3.10 -y
   conda activate nyukd
   ```
2. **Install PyTorch with CUDA** from the official selector (do NOT rely on plain pip,
   which may install the CPU-only build): https://pytorch.org/get-started/locally/
3. Install the rest:
   ```bash
   pip install -r requirements.txt
   ```
4. In VS Code: open the folder, `Python: Select Interpreter` -> the `nyukd` env.
5. Verify the GPU is visible:
   ```python
   import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
   ```

## Data

Place a 40-class NYU Depth v2 split here:

```
data/nyuv2/
    train/  rgb/  depth/  label/      # 795 images
    test/   rgb/  depth/  label/      # 654 images
```

- `rgb`   : RGB images
- `depth` : 16-bit PNG depth maps (millimetres)
- `label` : 0 = void, 1..40 = the 40 NYUv2 classes

You can use a preprocessed 40-class release, or export from the official
`nyu_depth_v2_labeled.mat` + the 40-class mapping. Either way, **run the sanity check**
below to confirm your label convention matches what the loader expects.

```bash
python -m data.dataset
```

It prints tensor shapes and the unique label values — they should be a subset of
`0..39` plus `255` (void). If not, tell me your encoding and we adjust one line.

## 8GB notes
- Mixed precision (AMP) is on by default — keep it.
- Train at 240×320 (set in `config.py`); raise only if memory allows.
- Batch size: 8 for the student, 2–4 for RN50, ~2 for RN101 (use gradient accumulation
  for a larger effective batch).
- During distillation the teacher + student share the GPU. If RN101 KD runs OOM, we cache
  the teacher's soft logits to disk once and train against the cache.

## Roadmap
- [x] **Phase 1** — repo + environment + data pipeline  ← *you are here*
- [ ] Phase 2 — train the teacher (RN50 U-Net), then RN101
- [ ] Phase 3 — student baseline (RN18, RGB, no KD)
- [ ] Phase 4 — KD loss + train student-with-KD
- [ ] Phase 5 — add depth (RGB-D) and rerun
- [ ] Phase 6 — temperature / α sweeps
- [ ] Phase 7 — evaluation + figures (mIoU, per-class IoU, confusion matrix, trade-off plot)
- [ ] Phase 8 — report, mapped to the course rubric
