# WARDROBE AI training data

## Selected dataset: Glance VTON Synthetic Pairs
- 45,365 train pairs + 7,683 test pairs.
- Men and women; upperwear and lowerwear.
- Each record has isolated garment, same garment worn by a synthetic model, clothing-agnostic mask and DensePose.
- Dataset card declares CC BY 4.0 and explicitly permits commercial use with attribution.
- Required credit: "Glance VTON Synthetic Dataset (2026)" plus https://huggingface.co/datasets/glanceai/VTON-Synthetic-Pairs

The dataset is approximately 15 GB to download. Source images are synthetic; this helps reduce personal-data risk, but the dataset card notes that a small fraction of pairs may contain visual mismatches.

## Prepare
Install `datasets`, `pillow`, `torch`, `torchvision`. Then:
```bash
python training/prepare_glance_vton.py --out training/data/glance-vton --split all
```
For a small first inspection:
```bash
python training/prepare_glance_vton.py --configs mens-upperwear --limit 24 --out /tmp/glance-check
```
If the mask highlights the preserved body instead of the garment region, rerun with `--invert-mask`. The script rejects implausible mask coverage rather than silently preparing a broken dataset.

## License and attribution
CC BY 4.0 permits commercial use, subject to attribution. Preserve the dataset credit and license in product documentation and model cards. The source dataset is synthetic and does not guarantee perfect garment fidelity; hold out test samples and manually inspect outputs.

## Training status
Dataset acquisition/preparation is automated. No model training has yet been run; the environment currently has CPU-only PyTorch and no GPU. Dataset preparation alone does not produce trained weights.
