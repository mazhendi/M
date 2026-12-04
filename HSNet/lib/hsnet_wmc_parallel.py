"""Parallel WMC topology; existing A/B/C operators are reused unchanged."""
import os
import torch
from torch import nn
from lib.pvtv2 import pvt_v2_b2
from lib.hsnet_upstream import BasicConv2d, HybridAttention, HybridSenmentic
from lib.hsnet_wmc import (HSNetWMC, WaveletRefinement, MambaReconstruction,
                           ScaleAttentionPrediction)


class HSNetWMCParallel(HSNetWMC):
    """Four independent post-encoder paths, no recursive decoder fusion.

    F1=A64(E1); F2=A128(E2); F3=B320->128(A320(E3));
    F4=B512->320(transfer(E4)). B retains its original final x2 resize.
    C receives widths64/128/128/320 and aligns all four maps internally.
    Reuses the five-logit forward contract without allocating unused stages.
    """
    def __init__(self,pretrained=None,replace_csa=True,replace_hsc=True,use_c=True):
        nn.Module.__init__(self)
        self.backbone=pvt_v2_b2()
        if pretrained is not None:
            if not os.path.isfile(pretrained):
                raise FileNotFoundError('PVTv2 checkpoint missing: '+str(pretrained))
            weights=torch.load(pretrained,map_location='cpu',weights_only=True)
            weights={k:v for k,v in weights.items() if k not in {'head.weight','head.bias'}}
            self.backbone.load_state_dict(weights,strict=True)
        self.shallow=nn.ModuleList(
            WaveletRefinement(c) if replace_csa else HybridAttention(c,c)
            for c in (64,128,320))
        block=MambaReconstruction if replace_hsc else HybridSenmentic
        self.deep3=block(320,128)
        self.transfer=BasicConv2d(512,512,1,padding=0)
        self.deep4=block(512,320)
        widths=(64,128,128,320)
        for i,c in enumerate(widths,1):setattr(self,'out'+str(i),nn.Conv2d(c,1,1))
        self.prediction_fusion=ScaleAttentionPrediction(channels=widths) if use_c else None

    def decode_features(self,encoded):
        e1,e2,e3,e4=encoded
        return (self.shallow[0](e1),self.shallow[1](e2),
                self.deep3(self.shallow[2](e3)),self.deep4(self.transfer(e4)))
