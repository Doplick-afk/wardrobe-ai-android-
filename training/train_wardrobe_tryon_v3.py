#!/usr/bin/env python3
"""Train WARDROBE AI VTON v3 from paired person/garment/target/mask triplets."""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from wardrobe_tryon_model_v3 import WardrobeTryOnV3, parameter_count


class PairedTryOnDataset(Dataset):
    def __init__(self, root, manifest, split, size, augment=False):
        self.root = Path(root)
        rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.rows = [row for row in rows if row.get("split") == split]
        self.augment = augment
        self.image_transform = Compose([
            Resize((size, size)),
            ToTensor(),
            Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.mask_transform = Compose([Resize((size, size), interpolation=Image.Resampling.NEAREST), ToTensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        person = Image.open(self.root / row["person"]).convert("RGB")
        garment = Image.open(self.root / row["garment"]).convert("RGB")
        target = Image.open(self.root / row["target"]).convert("RGB")
        mask = Image.open(self.root / row["mask"]).convert("L")
        if self.augment and random.random() < 0.5:
            person, garment, target, mask = [
                ImageOps.mirror(image) for image in (person, garment, target, mask)
            ]
        return (
            self.image_transform(person),
            self.image_transform(garment),
            self.mask_transform(mask).clamp(0, 1),
            self.image_transform(target),
        )


def total_variation(flow):
    return (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean() + (
        flow[:, :, 1:, :] - flow[:, :, :-1, :]
    ).abs().mean()


def tryon_loss(prediction, target, mask, flow):
    expanded = mask.expand_as(target)
    inside = ((prediction - target).abs() * expanded).sum() / (expanded.sum() + 1e-6)
    outside = ((prediction - target).abs() * (1 - expanded)).mean()
    dx_pred = prediction[:, :, :, 1:] - prediction[:, :, :, :-1]
    dx_true = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_pred = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
    dy_true = target[:, :, 1:, :] - target[:, :, :-1, :]
    dx_mask = mask[:, :, :, 1:].expand_as(dx_pred)
    dy_mask = mask[:, :, 1:, :].expand_as(dy_pred)
    edge = ((dx_pred - dx_true).abs() * dx_mask).mean() + ((dy_pred - dy_true).abs() * dy_mask).mean()
    return inside + 0.15 * outside + 0.08 * edge + 0.002 * total_variation(flow)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default="runs/wardrobe-vton-v3")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", default="", help="Checkpoint to resume from")
    parser.add_argument("--save-every", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    train_data = PairedTryOnDataset(args.data_root, args.manifest, "train", args.size, augment=True)
    val_data = PairedTryOnDataset(args.data_root, args.manifest, "val", args.size)
    if device.type != "cuda":
        raise SystemExit("CUDA GPU is required; refusing to run training on CPU.")
    if len(train_data) < 1000 or len(val_data) < 100:
        raise SystemExit(
            f"Need at least 1000 train and 100 validation triplets; found {len(train_data)} and {len(val_data)}."
        )
    train_loader = DataLoader(
        train_data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", drop_last=True,
    )
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    model = WardrobeTryOnV3(args.base).to(device)
    print("parameters", parameter_count(model), "device", device, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint: optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint: scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint: scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best = float(checkpoint.get("best_val_loss", checkpoint.get("val_loss", best)))
        print(f"Resumed at epoch {start_epoch}; best={best:.5f}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_total = 0.0
        for person, garment, mask, target in train_loader:
            person, garment, mask, target = [
                tensor.to(device, non_blocking=True) for tensor in (person, garment, mask, target)
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                auxiliary = model(person, garment, mask, return_aux=True)
                loss = tryon_loss(auxiliary["image"], target, mask, auxiliary["flow"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_total += loss.item()

        model.eval()
        val_total = 0.0
        with torch.inference_mode():
            for person, garment, mask, target in val_loader:
                person, garment, mask, target = [
                    tensor.to(device) for tensor in (person, garment, mask, target)
                ]
                prediction = model(person, garment, mask)
                val_total += tryon_loss(prediction, target, mask, torch.zeros(
                    (person.shape[0], 2, person.shape[2], person.shape[3]), device=device
                )).item()

        train_loss = train_total / max(1, len(train_loader))
        val_loss = val_total / max(1, len(val_loader))
        scheduler.step()
        print(
            f"epoch {epoch}/{args.epochs} train={train_loss:.5f} val={val_loss:.5f}",
            flush=True,
        )
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_loss": best,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "config": {"size": args.size, "base": args.base, "architecture": "WardrobeTryOnV3"},
        }
        torch.save(state, output / "last.pt")
        if val_loss < best:
            best = val_loss
            state["best_val_loss"] = best
            torch.save(state, output / "best.pt")
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(state, output / f"epoch-{epoch:04d}.pt")
    print("best validation loss", best)


if __name__ == "__main__":
    main()
