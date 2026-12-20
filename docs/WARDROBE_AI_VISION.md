# WARDROBE AI Vision — model and training plan

## Integrated baseline

- Model: HasanKabir23/Yolov26s-DeepFashion2, YOLO26s-seg, ONNX.
- Model card license: Apache-2.0.
- Input documented in the model details: 416×416.
- 13 garment classes: short/long sleeve tops, short/long sleeve outerwear, vest, sling, shorts, trousers, skirt, short/long sleeve dress, vest dress, sling dress.
- The APK build downloads the ONNX file into Android assets; inference is performed by ONNX Runtime Android on-device.
- Model card reports mAP50 0.55 and mAP50-95 0.43. These are author-reported validation metrics, not independently reproduced by this project.
- Model card describes limitations: western clothing bias, reduced accuracy with overlapping items, and incomplete class coverage.

Source: https://huggingface.co/HasanKabir23/Yolov26s-DeepFashion2

## Licensing and dataset hygiene

The model card declares Apache-2.0 for the released model. DeepFashion2's public repository describes its dataset and annotations but does not itself clearly grant a commercial image-training license. Do not assume a dataset is commercially reusable merely because it is downloadable.

For an in-house follow-up model, Fashionpedia is a candidate because its dataset card describes CC BY 4.0, 27 apparel categories, 19 parts, and 294 attributes. However, the original annotation package includes per-image license metadata. The preparation script therefore filters to explicit CC BY 4.0 image licenses and excludes unknown or non-matching licenses. Review attribution and image rights before distributing derived weights.

Sources:
- https://github.com/cvdfoundation/fashionpedia
- https://huggingface.co/datasets/detection-datasets/fashionpedia

## Training pipeline

Install Python dependencies with `pip install ultralytics huggingface_hub`. The fine-tuning code uses the Ultralytics training stack; review its AGPL-3.0/Enterprise licensing implications before shipping a derived model inside a commercial app.

1. Download Fashionpedia train images and annotations from the official project links using `bash training/download_and_prepare.sh`.
2. Run `python training/prepare_fashionpedia.py --images-zip train2020.zip --annotations instances_attributes_train2020.json --output training/data`.
3. Inspect the generated `license_report.json` and class counts. The script excludes images without explicit CC BY 4.0 license metadata.
4. Run `python training/train_wardrobe_vision.py --data training/data/data.yaml --base-checkpoint best.pt --epochs 30 --imgsz 416`.
5. Evaluate against the deterministic held-out validation split and inspect per-class precision/recall, mAP50-95, false positives, and segmentation quality before promoting a checkpoint.
6. Export to ONNX and verify numerical parity and output tensor shapes before bundling it into Android.

## Current limitations

- The Android plugin currently exposes detection labels and bounding boxes from the first ONNX output. It does not yet decode the segmentation prototype tensor into pixel masks.
- The image preprocessing currently resizes to a square; aspect-ratio-preserving letterbox preprocessing and exact inverse box mapping are next accuracy fixes.
- Model download is part of the build, so the resulting APK can run inference offline after installation.
- This repository does not yet contain a newly trained WARDROBE AI checkpoint. The training scripts establish a reproducible path; training must run on a suitable GPU runner and be evaluated before claiming it is complete.
- The model card's reported accuracy and latency have not been independently tested on the user's Android phone.

## Release gate

Do not claim production-ready recognition until the APK is built, model inference is tested on a real Android device with airplane mode enabled, and a labelled evaluation set demonstrates acceptable class-level precision/recall.
