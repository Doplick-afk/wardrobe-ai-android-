# WARDROBE AI — FASHN VTON v1.5 license review

Review date: 2026-12-20

Product constraint update: offline-only; no remote inference API.

## Decision

Select **FASHN VTON v1.5** as the provisional virtual try-on base for WARDROBE AI.

Official sources:
- Code: https://github.com/fashn-AI/fashn-vton-1.5
- Weights/model card: https://huggingface.co/fashn-ai/fashn-vton-1.5
- Model research page: https://fashn.ai/research/vton-1-5

## Main model and code

The official repository declares **Apache License 2.0**. The Hugging Face model card also declares **Apache-2.0** for the released model weights. Apache-2.0 permits commercial use, modification, and redistribution subject to its conditions (retain license/copyright notices, mark modified files, and include required notices).

The model accepts a person image and a garment image, supports tops, bottoms, and one-piece garments, and performs maskless pixel-space virtual try-on. The published model is approximately 1B parameters / about 2 GB of weights. Published output resolution is 576x864; the project reports approximately 8 GB VRAM for inference and recommends a dedicated GPU.

## Important third-party license exception

Do **not** ship the official `fashn-human-parser` dependency unchanged in a commercial WARDROBE AI build.

The FASHN Human Parser repository says its model inherits the **NVIDIA Source Code License for SegFormer**. That license expressly restricts use of the work and derivative works to non-commercial research or evaluation (except NVIDIA and affiliates). This conflicts with a commercial product.

The FASHN VTON repository lists these additional components:
- DWPose — Apache-2.0.
- YOLOX — Apache-2.0.
- FASHN Human Parser — NVIDIA SegFormer license (non-commercial restriction).

The FASHN VTON package imports `fashn-human-parser` in its standard pipeline, but the upstream pipeline supports `segmentation_free=True` and `garment_photo_type="flat-lay"`. In that mode, person masking and garment parsing are not needed. WARDROBE AI now applies a small pinned-source patch that bypasses parser initialization and both parser predictions, and supplies only the label metadata required at import time. The non-commercial parser package and weights are not installed or downloaded in our container. This parser-free mode is restricted to isolated flat-lay garment images; model-worn catalog photos still require a separately licensed parser or permission.

## Required integration conditions

1. Keep the FASHN VTON model code and weights under their Apache-2.0 terms.
2. Keep the current commercial integration restricted to segmentation-free person inputs and flat-lay garment images; do not enable parser-based model-worn garment input until a commercially licensed parser or written permission is obtained.
3. Audit every transitive dependency and every model checkpoint independently; a permissive top-level license does not override a restricted component license.
4. Preserve Apache-2.0 notices and mark our modifications.
5. Keep attribution and third-party notices in the app's legal/about materials.
6. Do not describe the original FASHN model as created from scratch by WARDROBE AI. We may accurately describe our own integration, modifications, fine-tuning, and resulting WARDROBE AI system.

## Comparison with initially considered models

- CatVTON: CC BY-NC-SA 4.0 — not suitable for commercial use without separate permission.
- IDM-VTON: code and checkpoints CC BY-NC-SA 4.0 — not suitable for commercial use without separate permission.
- StableVITON: CC BY-NC-SA 4.0 — not suitable for commercial use without separate permission.

## Hardware and product implications

The released FASHN VTON weights are not a practical direct runtime for an ordinary Android phone. The published baseline recommends a dedicated GPU and about 8 GB VRAM. Initial product integration should therefore use a remote GPU inference service; local/on-device inference can be investigated later through quantization, distillation, or a smaller separately licensed model.

## Status

- [x] Selected a commercially permissive VTON base candidate.
- [x] Reviewed the official code and model-weight license declarations.
- [x] Identified the non-commercial parser dependency that must not be included unchanged.
- [ ] Select and audit a commercially usable replacement human parser.
- [ ] Validate Android runtime compatibility and memory/performance feasibility.
- [ ] Integrate an on-device model into WARDROBE AI.
- [ ] Bundle or locally import weights; run real inference tests in airplane mode.
- [ ] Validate quality on diverse user photos and garments.

This is an engineering license review, not legal advice. Before commercial launch, obtain a legal review of the complete dependency, dataset, and model-weight chain.
