"""Current candidate: region-referenced A, axial global/local B, structural C.

Keeps the upstream native-width multiplicative decoder graph. Established
attention/convolution operators are not evidence of novelty or accuracy gains.
"""
import torch
from torch import nn
from torch.nn import functional as F
from lib.hsnet_replace import NativeHSNet, ChannelNorm


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class RegionReferencedCalibration(nn.Module):
    """A: E + scale * Conv(L * sigmoid(Conv(cat(L,R,L*R))))."""
    def __init__(self, channels):
        super().__init__()
        self.norm = ChannelNorm(channels)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.gate = nn.Conv2d(3 * channels, channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x):
        z = self.norm(x)
        regional = resize(F.avg_pool2d(z, 2, 2), z.shape[-2:])
        local = self.local(z)
        gate = self.gate(torch.cat((local, regional, local * regional), 1)).sigmoid()
        return x + self.scale * self.project(local * gate)


class AxisAttention(nn.Module):
    """Exact row/column self-attention; per-axis sequences restore NCHW."""
    def __init__(self, channels, axis, heads=4):
        super().__init__()
        if channels % heads or axis not in {'row', 'column'}:
            raise ValueError('Invalid attention channel/head/axis configuration')
        self.axis = axis
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True, dropout=0.)

    def forward(self, x):
        b, c, h, w = x.shape
        if self.axis == 'row':
            seq = x.permute(0, 2, 3, 1).reshape(b * h, w, c)
            out, _ = self.attn(seq, seq, seq, need_weights=False)
            return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        seq = x.permute(0, 3, 2, 1).reshape(b * w, h, c)
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        return out.reshape(b, w, h, c).permute(0, 3, 2, 1).contiguous()


class AxialComplementaryReconstruction(nn.Module):
    """B: native channel transition, independently gated local/global paths.

    Attention covers each row then each column, not a token bottleneck or Mamba.
    No direct L*G fusion. Two sigmoid gates need not sum to one. Original external
    multiplication with the calibrated encoder skip remains in decoder.forward.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1)
        self.local = nn.Sequential(ChannelNorm(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels),
            nn.GELU(), nn.Conv2d(out_channels, out_channels, 1))
        self.global_context = nn.Sequential(ChannelNorm(out_channels),
            AxisAttention(out_channels, 'row'), AxisAttention(out_channels, 'column'),
            nn.Conv2d(out_channels, out_channels, 1))
        self.gate = nn.Conv2d(2 * out_channels, 2 * out_channels, 1)
        self.fuse = nn.Conv2d(2 * out_channels, out_channels, 1)
        self.scale = nn.Parameter(torch.full((1, out_channels, 1, 1), 1e-2))

    def forward(self, deep):
        x = self.project(deep)
        local = self.local(x)
        global_context = self.global_context(x)
        wl, wg = self.gate(torch.cat((local, global_context), 1)).sigmoid().chunk(2, 1)
        correction = self.fuse(torch.cat((wl * local, wg * global_context), 1))
        return F.interpolate(x + self.scale * correction, scale_factor=2,
                             mode='bilinear', align_corners=True)


class StructuralPredictionRefinement(nn.Module):
    """C: four raw logits -> average bypass + two-kernel residual correction.

    No sigmoid, variance gate or learned scalar weights for prediction scales.
    Set enabled=False to retain an exact average baseline and five-output API.
    """
    def __init__(self, hidden=16, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.project = nn.Sequential(nn.Conv2d(4, hidden, 1), nn.GELU())
            self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
            self.context = nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden)
            self.compress = nn.Conv2d(2 * hidden, 1, 1)
            self.scale = nn.Parameter(torch.tensor(1e-2))

    def forward(self, logits):
        if len(logits) != 4 or any(z.shape != logits[0].shape for z in logits):
            raise ValueError('C needs four aligned NCHW single-channel logits')
        if logits[0].ndim != 4 or logits[0].shape[1] != 1:
            raise ValueError('C inputs must be single-channel NCHW logits')
        joint = torch.cat(logits, 1)
        base = joint.mean(1, keepdim=True)
        if not self.enabled:
            return base
        z = self.project(joint)
        correction = self.compress(torch.cat((self.local(z), self.context(z)), 1))
        return base + self.scale * correction


class HSNetABC(NativeHSNet):
    """Returns (fused, p1, p2, p3, p4), all raw input-resolution logits.

    Loss: structure(fused) + aux_weight * sum(structure(pi)); aux_weight=.25.
    Inference uses fused only. Native widths fixed; no MSP and no Mamba.
    """
    def __init__(self, pretrained=None, replace_csa=True, replace_hsc=True, use_c=True):
        # Initialize with ORIGINAL modules, then replace desired modules once.
        super().__init__(pretrained, replace_csa=False, replace_hsc=False, msp=False)
        if replace_csa:
            self.decoder.hb1 = RegionReferencedCalibration(320)
            self.decoder.hb2 = RegionReferencedCalibration(128)
            self.decoder.hb3 = RegionReferencedCalibration(64)
        if replace_hsc:
            self.decoder.hs0 = AxialComplementaryReconstruction(512, 320)
            self.decoder.hs1 = AxialComplementaryReconstruction(320, 128)
            self.decoder.hs2 = AxialComplementaryReconstruction(128, 64)
        self.prediction_fusion = StructuralPredictionRefinement(enabled=use_c)

    def forward(self, image):
        logits = super().forward(image)
        return (self.prediction_fusion(logits), *logits)
