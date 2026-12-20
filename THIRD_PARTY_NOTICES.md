# Third-party notices

## FASHN VTON v1.5

- Project: https://github.com/fashn-AI/fashn-vton-1.5
- Model weights: https://huggingface.co/fashn-ai/fashn-vton-1.5
- License: Apache License 2.0
- Copyright: Copyright 2025 FASHN AI
- WARDROBE AI integration modifies the upstream inference pipeline to bypass the separately licensed human-parser model when using segmentation-free person inputs and flat-lay garments. See `server/vton/patch_fashn_runtime.py`.

## DWPose

- Project: https://github.com/IDEA-Research/DWPose
- License: Apache License 2.0 (verify the exact pinned revision and its assets before release).

## YOLOX

- Project: https://github.com/Megvii-BaseDetection/YOLOX
- License: Apache License 2.0 (verify the exact pinned revision and its assets before release).

## Explicitly excluded

FASHN Human Parser:
- Project: https://github.com/fashn-AI/fashn-human-parser
- Its README states that its fine-tuned model inherits the NVIDIA Source Code License for SegFormer.
- It is not included in the WARDROBE AI commercial inference container.
- The compatibility shim contains only label metadata copied from the upstream public label definitions; it does not include parser code or weights.

This notice is informational and does not replace the full license texts or legal review.
