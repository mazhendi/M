"""Simplified candidate C: alignment, concat fusion, spatial MLP, s+d residual.

Basic pointwise/depthwise operations follow common spatial feed-forward blocks;
this implementation does not establish novelty or improved accuracy.
"""
import torch
from torch import nn
from torch.nn import functional as F


class CrossLevelFusion(nn.Module):
    """Y = s + d + LayerScale(MLP(Fuse(cat(s,d)))).

    NCHW inputs may have different channels and spatial sizes. LayerNorm acts
    across channels independently at each pixel. Resize is bilinear, explicitly
    targeting the shallow size, including odd/non-square shapes. Disabling C
    keeps projections/resizing but returns only s+d for controlled ablation.
    """
    def __init__(self, width, enabled=True, shallow_channels=None,
                 deep_channels=None, expansion=2, layer_scale_init=1e-3):
        super().__init__()
        if width < 1 or expansion < 1:
            raise ValueError('width and expansion must be positive')
        self.enabled = enabled
        self.shallow_proj = nn.Conv2d(shallow_channels or width, width, 1)
        self.deep_proj = nn.Conv2d(deep_channels or width, width, 1)
        if enabled:
            self.fuse = nn.Conv2d(2 * width, width, 1)
            self.norm = nn.LayerNorm(width)
            hidden = width * expansion
            self.expand = nn.Conv2d(width, hidden, 1)
            self.spatial = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
            self.act = nn.GELU()
            self.compress = nn.Conv2d(hidden, width, 1)
            self.layer_scale = nn.Parameter(torch.full((1, width, 1, 1), layer_scale_init))

    def forward(self, shallow, deep):
        if shallow.ndim != 4 or deep.ndim != 4:
            raise ValueError('C expects two NCHW tensors')
        if shallow.shape[0] != deep.shape[0]:
            raise ValueError('C inputs must have the same batch size')
        s = self.shallow_proj(shallow)
        d = self.deep_proj(F.interpolate(deep, size=shallow.shape[-2:],
                                        mode='bilinear', align_corners=False))
        base = s + d
        if not self.enabled:
            return base
        fused = self.fuse(torch.cat((s, d), dim=1))
        normalized = self.norm(fused.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        correction = self.compress(self.act(self.spatial(self.expand(normalized))))
        return base + self.layer_scale * correction
