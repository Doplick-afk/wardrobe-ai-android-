#!/usr/bin/env python3
"""WARDROBE AI VTON v3: mask-guided garment warping and protected-region synthesis.

This is an original training architecture. It does not contain trained weights.
Inputs are a clothing-agnostic person image, a garment image, and a binary garment
region mask. Pixels outside the mask are copied from the person image exactly.
"""
import torch
from torch import nn
import torch.nn.functional as F


def norm(channels):
    return nn.GroupNorm(min(8, channels), channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            norm(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            norm(out_channels),
            nn.SiLU(),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.body(x) + self.skip(x)


class Encoder(nn.Module):
    def __init__(self, in_channels, base):
        super().__init__()
        widths = [base, base * 2, base * 4, base * 6]
        blocks = []
        previous = in_channels
        for width in widths:
            blocks.append(ConvBlock(previous, width))
            previous = width
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        features = []
        for index, block in enumerate(self.blocks):
            if index:
                x = F.avg_pool2d(x, 2)
            x = block(x)
            features.append(x)
        return features


class MaskGuidedGarmentWarp(nn.Module):
    def __init__(self, base=32, max_displacement=0.35):
        super().__init__()
        self.person_encoder = Encoder(4, base)
        self.garment_encoder = Encoder(3, base)
        self.match = nn.Sequential(
            ConvBlock(base * 12, base * 6),
            ConvBlock(base * 6, base * 4),
        )
        self.predict = nn.Conv2d(base * 4, 3, 3, padding=1)
        self.max_displacement = max_displacement

    def forward(self, person, garment, mask):
        person_features = self.person_encoder(torch.cat([person, mask], dim=1))[-1]
        garment_features = self.garment_encoder(garment)[-1]
        matched = self.match(torch.cat([person_features, garment_features], dim=1))
        matched = F.interpolate(matched, size=person.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.predict(matched)
        flow = torch.tanh(raw[:, :2]) * self.max_displacement
        visibility = torch.sigmoid(raw[:, 2:3])
        batch, _, height, width = person.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=person.device, dtype=person.dtype),
            torch.linspace(-1, 1, width, device=person.device, dtype=person.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([x, y], dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)
        grid = base_grid + flow.permute(0, 2, 3, 1)
        warped = F.grid_sample(
            garment, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return warped, visibility, flow


class SynthesisNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e0 = ConvBlock(8, base)
        self.e1 = ConvBlock(base, base * 2)
        self.e2 = ConvBlock(base * 2, base * 4)
        self.mid = ConvBlock(base * 4, base * 6)
        self.d2 = ConvBlock(base * 10, base * 4)
        self.d1 = ConvBlock(base * 6, base * 2)
        self.d0 = ConvBlock(base * 3, base)
        self.out = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, person, warped, visibility, mask):
        x0 = self.e0(torch.cat([person, warped, visibility, mask], dim=1))
        x1 = self.e1(F.avg_pool2d(x0, 2))
        x2 = self.e2(F.avg_pool2d(x1, 2))
        z = self.mid(F.avg_pool2d(x2, 2))
        z = self.d2(torch.cat([F.interpolate(z, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        z = self.d1(torch.cat([F.interpolate(z, size=x1.shape[-2:], mode="bilinear", align_corners=False), x1], 1))
        z = self.d0(torch.cat([F.interpolate(z, size=x0.shape[-2:], mode="bilinear", align_corners=False), x0], 1))
        return torch.tanh(self.out(z))


class WardrobeTryOnV3(nn.Module):
    """Mask-guided VTON with an exact copy-through path outside the target garment region."""
    def __init__(self, base=32):
        super().__init__()
        self.warp = MaskGuidedGarmentWarp(base)
        self.synthesis = SynthesisNet(base)

    def forward(self, person, garment, mask, return_aux=False):
        mask = mask.clamp(0, 1)
        warped, visibility, flow = self.warp(person, garment, mask)
        candidate = self.synthesis(person, warped, visibility, mask)
        result = mask * candidate + (1 - mask) * person
        if return_aux:
            return {
                "image": result,
                "warped_garment": warped,
                "visibility": visibility,
                "flow": flow,
                "candidate": candidate,
            }
        return result


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
