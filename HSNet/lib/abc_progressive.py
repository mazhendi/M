"""Candidate ABC framework. Official Mamba is required when B is enabled.

No CPU substitute is silently used for Mamba. Four heads are supervised and
only the finest head is used at inference. Base operators are established
mechanisms; performance and novelty remain unverified.
"""
import torch
from torch import nn
from torch.nn import functional as F
from lib.simple_c import CrossLevelFusion


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DetailPreservation(nn.Module):
    """A: local + parallel directional correction with an identity path."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.reduce = nn.Sequential(ChannelNorm(channels), nn.Conv2d(channels, hidden, 1))
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.horizontal = nn.Conv2d(hidden, hidden, (1, 5), padding=(0, 2), groups=hidden)
        self.vertical = nn.Conv2d(hidden, hidden, (5, 1), padding=(2, 0), groups=hidden)
        self.restore = nn.Sequential(nn.GELU(), nn.Conv2d(2 * hidden, channels, 1))
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))

    def forward(self, x):
        z = self.reduce(x)
        correction = self.restore(torch.cat((self.local(z), self.horizontal(z) + self.vertical(z)), 1))
        return x + self.scale * correction


class FourDirectionMamba(nn.Module):
    """Shared Mamba weights over four oriented raster sequences; restore and sum.

    Row sequences flatten H,W; column sequences flatten W,H. Reverse outputs
    are flipped back BEFORE restoring spatial coordinates. The official Mamba
    module retains its internal residual/activation conventions unchanged.
    """
    def __init__(self, channels):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as error:
            raise ImportError('New B requires official mamba-ssm and compatible CUDA extensions; use_b=False is an explicit ablation only.') from error
        self.scan = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        b, c, h, w = x.shape
        row = x.flatten(2).transpose(1, 2)
        col = x.transpose(2, 3).flatten(2).transpose(1, 2)
        row_out = self.scan(row.contiguous()) + self.scan(row.flip(1).contiguous()).flip(1)
        col_out = self.scan(col.contiguous()) + self.scan(col.flip(1).contiguous()).flip(1)
        return (row_out.transpose(1, 2).reshape(b, c, h, w)
                + col_out.transpose(1, 2).reshape(b, c, w, h).transpose(2, 3))


class DualResolutionMamba(nn.Module):
    """B: independent fine/coarse streams, no scale-selection or cross gates."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.reduce = nn.Sequential(ChannelNorm(channels), nn.Conv2d(channels, hidden, 1))
        def stream():
            return nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                 FourDirectionMamba(hidden))
        self.fine = stream()
        self.coarse = stream()
        self.fuse = nn.Conv2d(2 * hidden, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))

    def forward(self, x):
        z = self.reduce(x)
        # Explicit target size supports odd and rectangular feature maps.
        coarse_size = (max(1, z.shape[-2] // 2), max(1, z.shape[-1] // 2))
        coarse = self.coarse(F.adaptive_avg_pool2d(z, coarse_size))
        coarse = F.interpolate(coarse, size=z.shape[-2:], mode='bilinear', align_corners=False)
        return x + self.scale * self.fuse(torch.cat((self.fine(z), coarse), 1))


class ProgressiveABCDecoder(nn.Module):
    """A on native E1/E2, B on native E3/E4, then project to common width."""
    def __init__(self, width=64, use_a=True, use_b=True, use_c=True):
        super().__init__()
        channels = (64, 128, 320, 512)
        self.refiners = nn.ModuleList([
            DetailPreservation(c) if i < 2 and use_a else
            DualResolutionMamba(c) if i >= 2 and use_b else nn.Identity()
            for i, c in enumerate(channels)
        ])
        self.projections = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.fusions = nn.ModuleList(CrossLevelFusion(width, enabled=use_c) for _ in range(3))

    def forward(self, features):
        pyramid = [p(a(x)) for p, a, x in zip(self.projections, self.refiners, features)]
        decoded = [pyramid[3]]
        for i in (2, 1, 0):
            decoded.append(self.fusions[i](pyramid[i], decoded[-1]))
        return tuple(reversed(decoded))
