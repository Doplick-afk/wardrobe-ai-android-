#!/usr/bin/env python3
"""Evaluate a candidate fashion checkpoint and export machine-readable metrics.

Example:
  python training/evaluate_wardrobe_vision.py --data training/data/data.yaml --weights runs/.../best.pt
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="runs/wardrobe-vision/evaluation")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"Checkpoint not found: {weights}")

    model = YOLO(str(weights))
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split="val",
        plots=True,
        verbose=True,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "weights": str(weights.resolve()),
        "data": str(Path(args.data).resolve()),
        "image_size": args.imgsz,
        "metrics": {
            "box_map50": float(metrics.box.map50),
            "box_map50_95": float(metrics.box.map),
            "box_precision": float(metrics.box.mp),
            "box_recall": float(metrics.box.mr),
        },
        "classes": [str(x) for x in getattr(model, "names", {}).values()],
        "note": "Metrics are from this validation run; review per-class plots and segmentation metrics before release.",
    }
    if getattr(metrics, "seg", None) is not None:
        report["metrics"].update({
            "mask_map50": float(metrics.seg.map50),
            "mask_map50_95": float(metrics.seg.map),
            "mask_precision": float(metrics.seg.mp),
            "mask_recall": float(metrics.seg.mr),
        })

    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation report: {report_path}")

    if args.export_onnx:
        exported = model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        print(f"ONNX candidate: {exported}")


if __name__ == "__main__":
    main()
