#!/usr/bin/env python3
"""Run a trained WARDROBE AI VTON v3 checkpoint on a person, garment, and garment-region mask."""
import argparse
import torch
from PIL import Image
from torchvision.transforms import Compose, Normalize, Resize, ToPILImage, ToTensor
from wardrobe_tryon_model_v3 import WardrobeTryOnV3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--person", required=True, help="Clothing-agnostic person image")
    parser.add_argument("--garment", required=True)
    parser.add_argument("--mask", required=True, help="White garment region, black elsewhere")
    parser.add_argument("--output", default="wardrobe-tryon-v3.png")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    config = checkpoint["config"]
    model = WardrobeTryOnV3(config.get("base", 32)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    image_tf = Compose([
        Resize((config["size"], config["size"])),
        ToTensor(),
        Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    mask_tf = Compose([Resize((config["size"], config["size"]), interpolation=Image.Resampling.NEAREST), ToTensor()])
    person = image_tf(Image.open(args.person).convert("RGB")).unsqueeze(0).to(device)
    garment = image_tf(Image.open(args.garment).convert("RGB")).unsqueeze(0).to(device)
    mask = mask_tf(Image.open(args.mask).convert("L")).unsqueeze(0).to(device).clamp(0, 1)
    with torch.inference_mode():
        output = model(person, garment, mask)[0].cpu()
    ToPILImage()(((output.clamp(-1, 1) + 1) / 2)).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
