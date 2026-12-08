"""Polyp-PVT topology with ABC replacements, not the previous U-shaped decoder.

Architecture attribution: Dong et al., Polyp-PVT, CAAI AIR 2023.
https://github.com/DengPingFan/Polyp-PVT
A replaces CIM on F1; B replaces CFM on F2/F3/F4; C replaces SAM.
Both native predictions are 1/8; exported prediction sums their raw logits.
"""
from pathlib import Path
import torch
from torch import nn
from lib.image_abc import (MultiGranularityA, ChannelSpatialFusionB,
                           WaveletReconstructionStage, projection, resize)


class DeepFusionB(nn.Module):
    """Three projected deep scales, fused coarse-to-fine to F2 resolution."""
    def __init__(self,width):
        super().__init__()
        self.project=nn.ModuleList(projection(c,width) for c in (128,320,512))
        self.fuse16=ChannelSpatialFusionB(width,width,width)
        self.fuse8=ChannelSpatialFusionB(width,width,width)

    def forward(self,f2,f3,f4):
        p2,p3,p4=[p(x) for p,x in zip(self.project,(f2,f3,f4))]
        return self.fuse8(self.fuse16(p4,p3),p2)


class ShallowGuidedC(nn.Module):
    """Match the author's SAM interface: deep feature + aligned shallow feature.

    Channel/spatial fusion followed by size-preserving Haar processing.
    This reuses our operators, not the original SAM's graph reasoning.
    """
    def __init__(self,width):
        super().__init__()
        self.fuse=ChannelSpatialFusionB(width,width,width)
        self.wavelet=WaveletReconstructionStage(width,width)

    def forward(self,region,detail):
        fused=self.fuse(region,detail)
        return self.wavelet(fused,fused.shape[-2:])


class PolypPVTABC(nn.Module):
    """Return (deep-region logits, shallow-guided logits), both at input size."""
    def __init__(self,pretrained=None,width=32):
        super().__init__()
        if width<8 or width%8:raise ValueError('width must be a positive multiple of8')
        from lib.pvtv2 import pvt_v2_b2
        self.backbone=pvt_v2_b2()
        if pretrained is not None:
            if not Path(pretrained).is_file():raise FileNotFoundError(pretrained)
            try:
                weights=torch.load(pretrained,map_location='cpu',weights_only=True)
            except TypeError:  # torch1.7 official environment
                weights=torch.load(pretrained,map_location='cpu')
            weights={k:v for k,v in weights.items() if k not in {'head.weight','head.bias'}}
            self.backbone.load_state_dict(weights,strict=True)
        self.a=MultiGranularityA(64)
        self.shallow_projection=projection(64,width)
        self.b=DeepFusionB(width)
        self.c=ShallowGuidedC(width)
        self.out_region=nn.Conv2d(width,1,1)
        self.out_guided=nn.Conv2d(width,1,1)

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or min(image.shape[-2:])<32:
            raise ValueError('Expected RGB NCHW, min size32')
        f1,f2,f3,f4=self.backbone(image)
        detail=self.shallow_projection(self.a(f1))
        region=self.b(f2,f3,f4)
        # Polyp-PVT aligns shallow features DOWN to the deep fusion's 1/8 grid.
        detail=resize(detail,region.shape[-2:])
        guided=self.c(region,detail)
        size=image.shape[-2:]
        return resize(self.out_region(region),size),resize(self.out_guided(guided),size)

    @staticmethod
    def inference_logits(outputs):
        return outputs[0]+outputs[1]
