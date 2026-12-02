"""Replace HSNet's CSA/HSC internally while preserving its native decoder graph.

Upstream: baiboat/HSNet, lib/pvt.py, blob 76cca1cf02932319ae1d6a25c27509eb1d565646.
Established depthwise convolutions, channel attention and residual FFNs are
building blocks, not claims of novel mechanisms or validated improvements.
"""
import os
import torch
from torch import nn
from torch.nn import functional as F
from lib.pvtv2 import pvt_v2_b2
from lib.hsnet_upstream import Decoder as OriginalDecoder
from lib.hsnet_upstream import Linear_Eca_block


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DetailContextCSA(nn.Module):
    """CSA replacement: same-shape skip filtering without channel splitting.

    Local 3x3 and two directional 1x5/5x1 paths use all input channels. Their
    joint feature is channel-calibrated, then added as a small residual to the
    skip. This is deliberately separate from deep semantic propagation.
    """
    def __init__(self, channels):
        super().__init__()
        self.norm = ChannelNorm(channels)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.horizontal = nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels)
        self.vertical = nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels)
        self.fuse = nn.Sequential(nn.Conv2d(2 * channels, channels, 1), nn.GELU())
        self.channel = Linear_Eca_block()
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x):
        z = self.norm(x)
        detail = self.fuse(torch.cat((self.local(z), self.horizontal(z) + self.vertical(z)), 1))
        return x + self.scale * detail * self.channel(detail)


class LocalContextHSC(nn.Module):
    """HSC replacement: native channel transition + local/global residual context.

    Matches original HSC one-input API, output channels, and x2 spatial size.
    Context is pooled to at most 4x4 BEFORE its FFN, then resized. No quadratic
    full-resolution attention and no Mamba dependency. The decoder's subsequent
    elementwise product with its CSA skip is retained unmodified.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                     nn.BatchNorm2d(out_channels), nn.GELU())
        self.norm = ChannelNorm(out_channels)
        self.local = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels),
            nn.GELU(), nn.Conv2d(out_channels, out_channels, 1))
        hidden = max(8, out_channels // 2)
        self.context = nn.Sequential(nn.Conv2d(out_channels, hidden, 1), nn.GELU(),
                                     nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                     nn.GELU(), nn.Conv2d(hidden, out_channels, 1))
        self.mix = nn.Conv2d(2 * out_channels, out_channels, 1)
        self.scale = nn.Parameter(torch.full((1, out_channels, 1, 1), 1e-2))

    def forward(self, x):
        base = self.project(x)
        z = self.norm(base)
        target = (min(4, z.shape[-2]), min(4, z.shape[-1]))
        context = self.context(F.adaptive_avg_pool2d(z, target))
        context = F.interpolate(context, size=z.shape[-2:], mode='bilinear', align_corners=False)
        refined = base + self.scale * self.mix(torch.cat((self.local(z), context), 1))
        return F.interpolate(refined, scale_factor=2, mode='bilinear', align_corners=True)


class NativeReplacementDecoder(OriginalDecoder):
    """Use the upstream forward unchanged; replace only active module instances."""
    def __init__(self, replace_csa=True, replace_hsc=True):
        super().__init__()
        if replace_csa:
            self.hb1 = DetailContextCSA(320)
            self.hb2 = DetailContextCSA(128)
            self.hb3 = DetailContextCSA(64)
        if replace_hsc:
            self.hs0 = LocalContextHSC(512, 320)
            self.hs1 = LocalContextHSC(320, 128)
            self.hs2 = LocalContextHSC(128, 64)
        # hb0 is instantiated but never called in the upstream decoder. Keeping
        # it preserves baseline parameter/state compatibility; do not activate it.


class NativeHSNet(nn.Module):
    """Native widths (64,128,320,512), original topology; MSP opt-in only.

    Outputs four full-input-resolution logits, finest first. Requires input
    dimensions divisible by 32 to preserve the upstream exact x2 fusion graph.
    MSP=False returns unweighted logits; infer using the finest head only.
    MSP=True is for an explicit original-reference experiment; sum four heads.
    """
    def __init__(self, pretrained=None, replace_csa=True, replace_hsc=True, msp=False):
        super().__init__()
        self.backbone = pvt_v2_b2()
        if pretrained is not None:
            if not os.path.isfile(pretrained):
                raise FileNotFoundError('PVTv2 checkpoint missing: '+str(pretrained))
            weights = torch.load(pretrained, map_location='cpu', weights_only=True)
            weights = {k: v for k,v in weights.items() if k not in {'head.weight','head.bias'}}
            self.backbone.load_state_dict(weights, strict=True)
        self.decoder = NativeReplacementDecoder(replace_csa, replace_hsc)
        self.out1 = nn.Conv2d(64, 1, 1)
        self.out2 = nn.Conv2d(128, 1, 1)
        self.out3 = nn.Conv2d(320, 1, 1)
        self.out4 = nn.Conv2d(512, 1, 1)
        self.msp = msp
        if msp:
            self.pooling = nn.AdaptiveAvgPool2d(1)
            for i,c in enumerate((64,128,320,512),1):
                setattr(self, 'dc'+str(i), nn.Conv2d(c,64,1))
                setattr(self, 'bn_dc'+str(i), nn.BatchNorm2d(64))
            self.fc1 = nn.Linear(64,64)
            self.fc2 = nn.Linear(64,4)
            self.relu = nn.ReLU()
            self.sigmoid = nn.Sigmoid()
            self.softmax = nn.Softmax(dim=1)  # upstream defines it but uses sigmoid

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('Expected NCHW RGB input')
        if any(s % 32 for s in image.shape[-2:]):
            raise ValueError('Native HSNet graph requires H and W divisible by 32')
        decoded = self.decoder(self.backbone(image))
        logits = [getattr(self,'out'+str(i))(z) for i,z in enumerate(decoded,1)]
        if self.msp:
            pooled = [self.pooling(getattr(self,'bn_dc'+str(i))(getattr(self,'dc'+str(i))(z)))
                      for i,z in enumerate(decoded,1)]
            coeff = self.sigmoid(self.fc2(self.relu(self.fc1(sum(pooled).flatten(1)))))
            logits = [z * coeff[:,i,None,None,None] for i,z in enumerate(logits)]
        return tuple(F.interpolate(z, size=image.shape[-2:], mode='bilinear', align_corners=False)
                     for z in logits)
