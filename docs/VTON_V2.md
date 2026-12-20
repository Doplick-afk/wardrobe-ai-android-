# WARDROBE AI — VTON v2

The original VTON v2 pipeline has two trainable stages:
1. GarmentWarp: separate multi-scale person and garment encoders predict dense displacement and visibility; grid sampling geometrically warps the garment.
2. SynthesisNet: an occlusion-aware U-Net synthesizes the dressed image and a learned visibility gate.

The model is initialized randomly. No third-party try-on checkpoint is used. Architecture code is not equivalent to trained weights.

## Data
Each JSONL row must contain person, garment and target paths. The target must show the exact same person wearing that exact garment. Example:
{"person":"person/1.jpg","garment":"garment/1.jpg","target":"target/1.jpg","split":"train"}

Training refuses fewer than 1,000 train and 100 validation triplets. Commercially usable rights are required. High-quality production results require much larger, diverse paired datasets and held-out evaluation.

## Smoke test
python training/test_wardrobe_tryon_v2.py

## Training
python training/train_wardrobe_tryon_v2.py --data-root /path/to/data --manifest /path/to/manifest.jsonl --device cuda

## Inference after training
python training/infer_wardrobe_tryon_v2.py --checkpoint runs/wardrobe-vton-v2/best.pt --person person.jpg --garment garment.jpg --output result.png

## Status
Source, training, inference and a CPU shape test are provided. No trained checkpoint exists yet. Do not expose this as working realistic try-on until training and held-out evaluation pass.
