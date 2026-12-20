# WARDROBE AI VTON v3

VTON v3 is the next from-scratch training baseline for offline virtual try-on.

## Design

- Inputs: clothing-agnostic person photo, garment photo, and a binary garment-region mask.
- A dual encoder learns garment/person feature matching and predicts a dense sampling flow.
- A synthesis U-Net refines the warped garment using person, mask, and visibility features.
- The final output is composited through the garment mask. Pixels outside the mask are copied from the input person exactly; the network cannot repaint the background, face, or unmasked body regions.
- Training loss emphasizes the garment region, adds a low-weight context term and edge consistency, and regularizes flow smoothness.

## Dataset

Use the paired Glance VTON Synthetic Pairs dataset prepared by training/prepare_glance_vton.py. It is CC BY 4.0 according to its dataset card; preserve the required attribution in THIRD_PARTY_NOTICES.md. The preparation script creates person/garment/target/mask triplets and rejects suspicious mask coverage. Inspect the mask polarity on sample images before preparing the full dataset.

Example training command:

    python training/prepare_glance_vton.py --out training/data/glance-vton --split all
    python training/train_wardrobe_tryon_v3.py --data-root training/data/glance-vton --manifest training/data/glance-vton/manifest.jsonl --device cuda

The trainer requires at least 1,000 train and 100 validation triplets. Use a CUDA-capable GPU for real training; the repository's standard GitHub Actions runners are CPU-only and are used only for shape/gradient smoke tests.

## Android export

After a real checkpoint has been trained and validated:

    python training/export_wardrobe_tryon_v3.py --checkpoint runs/wardrobe-vton-v3/best.pt --output wardrobe-tryon-v3.onnx

The export has three fixed-shape inputs: person_agnostic, garment, and garment_mask. It is not yet packaged in the Android app. The phone still needs a compatible on-device garment-mask/agnostic-person preprocessing path, and the exported graph must pass ONNX Runtime Android parity and latency tests.

## Honest status

The architecture and training/export code are implemented and CPU smoke-tested. There are no trained VTON v3 weights yet. This is not a working try-on model until training, real-image evaluation, Android export, and physical-device validation are complete. No overlay fallback or remote inference is used.
