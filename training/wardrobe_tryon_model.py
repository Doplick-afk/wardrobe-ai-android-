#!/usr/bin/env python3
"""WARDROBE TRY-ON: original conditional diffusion network (trained from random initialization).

This is WARDROBE AI source code, not a wrapper around a third-party try-on model.
Inputs: person RGB, garment RGB, target RGB. The first training baseline learns
conditional image synthesis; pose/region conditioning can be added as licensed
paired annotations become available.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000) / max(half - 1, 1)
    freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -scale)
    args = t.float().reshape(-1, 1) * freqs.reshape(1, -1)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    return F.pad(emb, (0, dim - emb.shape[1]))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(temb, cout))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(e).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class WardrobeTryOn(nn.Module):
    """Compact conditional DDPM U-Net; all parameters initialized and trained by WARDROBE AI."""
    def __init__(self, base: int = 64, time_dim: int = 256):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(time_dim, time_dim * 2), nn.SiLU(),
                                  nn.Linear(time_dim * 2, time_dim))
        self.time_dim = time_dim
        self.in_conv = nn.Conv2d(9, base, 3, padding=1)
        self.d1 = ResBlock(base, base, time_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.d2 = ResBlock(base * 2, base * 2, time_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)
        self.d3 = ResBlock(base * 4, base * 4, time_dim)
        self.down3 = nn.Conv2d(base * 4, base * 4, 4, stride=2, padding=1)
        self.mid1 = ResBlock(base * 4, base * 4, time_dim)
        self.mid2 = ResBlock(base * 4, base * 4, time_dim)
        self.up3 = nn.ConvTranspose2d(base * 4, base * 4, 4, stride=2, padding=1)
        self.u3 = ResBlock(base * 8, base * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, stride=2, padding=1)
        self.u2 = ResBlock(base * 4, base * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.u1 = ResBlock(base * 2, base, time_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 3, 3, padding=1))

    def forward(self, noisy_target, person, garment, timestep):
        e = self.time(timestep_embedding(timestep, self.time_dim))
        x = self.in_conv(torch.cat([noisy_target, person, garment], dim=1))
        a = self.d1(x, e)
        b = self.d2(self.down1(a), e)
        c = self.d3(self.down2(b), e)
        h = self.mid2(self.mid1(self.down3(c), e), e)
        h = self.u3(torch.cat([self.up3(h), c], dim=1), e)
        h = self.u2(torch.cat([self.up2(h), b], dim=1), e)
        h = self.u1(torch.cat([self.up1(h), a], dim=1), e)
        return self.out(h)


def cosine_alpha_bar(steps: int, device):
    s = 0.008
    x = torch.linspace(0, steps, steps + 1, device=device)
    f = torch.cos(((x / steps + s) / (1 + s)) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0)
