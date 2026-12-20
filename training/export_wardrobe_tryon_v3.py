#!/usr/bin/env python3
"""Export a trained VTON v3 checkpoint to a fixed-shape ONNX model for Android ONNX Runtime."""
import argparse
import torch
from wardrobe_tryon_model_v3 import WardrobeTryOnV3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="wardrobe-tryon-v3.onnx")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    size = int(config["size"])
    model = WardrobeTryOnV3(int(config.get("base", 32)))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    person = torch.zeros(1, 3, size, size)
    garment = torch.zeros(1, 3, size, size)
    mask = torch.ones(1, 1, size, size)
    torch.onnx.export(
        model, (person, garment, mask), args.output,
        input_names=["person_agnostic", "garment", "garment_mask"],
        output_names=["tryon_image"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print("Exported", args.output, "input size", size, "checkpoint epoch", checkpoint["epoch"])


if __name__ == "__main__":
    main()
