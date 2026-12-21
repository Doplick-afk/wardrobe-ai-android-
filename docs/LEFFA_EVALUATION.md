# Leffa evaluation path for WARDROBE AI

Date: 2026-12-21

## Decision

Leffa is selected as the next **quality-evaluation candidate**, not as a production Android model yet.

Official sources:
- Code: https://github.com/franciszzj/Leffa
- Weights: https://huggingface.co/franciszzj/Leffa
- Official demo: https://huggingface.co/spaces/franciszzj/Leffa
- Paper: https://arxiv.org/abs/2412.08486

The upstream app uses a diffusion-based try-on model at 768x1024. It preprocesses the person with human parsing and OpenPose, and uses DensePose. The app loads VITON-HD and DressCode try-on checkpoints plus a pose-transfer checkpoint. Its README reports 6-second inference on an A100 with float16; this is not evidence that it will run on a phone or a small Colab GPU.

## What was added

- `training/WARDROBE_AI_LEFFA_QUALITY_TEST.ipynb`: phone-friendly Colab GPU test that launches the upstream official Gradio app, exposes a temporary share link, and asks the user to test their own person/garment photos.
- `training/validate_leffa_notebook.py`: structural JSON and content checks.
- `.github/workflows/validate-leffa-notebook.yml`: CI validation for the notebook.

## Test protocol

Start with VITON-HD, 30 inference steps, guidance scale 2.5, repaint off. Test:
1. Person photo + a clearly photographed upper-body garment.
2. Same person + a garment with a visible print/logo.
3. Person + lower-body garment or dress (select matching category).
4. Different person and garment to check repeatability.

Pass criteria:
- correct garment category and silhouette;
- dominant color and visible print/logo retained;
- no colored square/blurred patch;
- face, hands and background remain intact;
- generated mask covers the intended garment region only.

The debug mask and DensePose should be inspected when output quality is poor.

## Critical limits

- This notebook tests the official upstream pipeline; it does not export an Android model and does not change the main branch.
- The upstream demo downloads large checkpoints and initializes several models. A GPU runtime with at least 12 GiB VRAM is a practical minimum; L4/A100 is preferred. A T4 may run out of memory.
- Main Leffa code/model card state MIT, but every auxiliary checkpoint, parser, pose model, and dataset needs its own license review before commercial redistribution. Academic dataset training does not automatically grant commercial rights.
- The Colab public Gradio URL is temporary. Do not upload sensitive photos or leave the session public.
- Do not claim Android offline support until a separate mobile runtime implementation is benchmarked and verified on a physical Android device.

## Current status

- [x] Isolated experiment branch created from main.
- [x] Colab test notebook committed.
- [ ] Notebook CI validation.
- [ ] GPU inference on user-provided real photos.
- [ ] Visual quality acceptance.
- [ ] Full auxiliary-model license audit.
- [ ] Android deployment feasibility benchmark.
