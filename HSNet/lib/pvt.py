"""HSNet model-only research redesign. Original backbone and four-logit API."""
import os
import torch
from torch import nn
from torch.nn import functional as F
from lib.pvtv2 import pvt_v2_b2


def resize(feature, size):
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)


class LocalContext(nn.Module):
    """Module A: residual local-context encoding at each projected scale."""

    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )

    def forward(self, feature):
        return feature + self.local(feature)


class PyramidFusion(nn.Module):
    """Combine projected skip features with spatially gated decoder context."""

    def __init__(self, width, adaptive):
        super().__init__()
        self.gate = nn.Conv2d(2 * width, width, 1) if adaptive else None
        self.refine = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )

    def forward(self, skip, deep):
        context = resize(deep, skip.shape[-2:])
        if self.gate is not None:
            context = context * self.gate(torch.cat((skip, context), dim=1)).sigmoid()
        return skip + self.refine(skip + context)


class DetailRefinement(nn.Module):
    """Use learned shallow detail to correct the finest segmentation logits."""

    def __init__(self, width):
        super().__init__()
        self.correction = nn.Sequential(
            nn.Conv2d(2 * width + 1, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, shallow, decoded, logits):
        local_mean = F.avg_pool2d(shallow, 3, stride=1, padding=1, count_include_pad=False)
        detail = shallow - local_mean
        return logits + self.correction(torch.cat((detail, decoded, logits), dim=1))


class Decoder(nn.Module):
    """Modules A and B form a four-scale top-down decoder."""

    def __init__(self, width=32, local_context=True, adaptive_fusion=True):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.GroupNorm(8, width))
            for c in (64, 128, 320, 512)
        )
        self.context = nn.ModuleList(
            LocalContext(width) if local_context else nn.Identity() for _ in range(4)
        )
        self.fusions = nn.ModuleList(PyramidFusion(width, adaptive_fusion) for _ in range(3))

    def forward(self, features):
        skips = [context(project(feature)) for context, project, feature
                 in zip(self.context, self.projections, features)]
        decoded = [skips[-1]]
        for fusion, skip in zip(self.fusions, reversed(skips[:-1])):
            decoded.append(fusion(skip, decoded[-1]))
        return tuple(reversed(decoded)), skips[0]


class HSNet(nn.Module):
    """Drop-in model for original Train.py and Test.py.

    A local-context residual, B gated fusion, C detail logit correction.
    Old HSNet decoder checkpoints require retraining.
    """

    def __init__(self, channel=32, pretrained="./pretrained_pth/pvt_v2_b2.pth",
                 local_context=True, adaptive_fusion=True, detail_refinement=True):
        super().__init__()
        if channel < 8 or channel % 8:
            raise ValueError("channel must be a positive multiple of 8")
        self.backbone = pvt_v2_b2()
        if pretrained is not None and os.path.isfile(pretrained):
            weights = torch.load(pretrained, map_location="cpu", weights_only=True)
            weights = {k: v for k, v in weights.items() if k not in {"head.weight", "head.bias"}}
            self.backbone.load_state_dict(weights, strict=True)
        elif pretrained is not None:
            import warnings
            warnings.warn("Backbone checkpoint absent; using random initialization.", stacklevel=2)
        self.decoder = Decoder(channel, local_context, adaptive_fusion)
        self.heads = nn.ModuleList(nn.Conv2d(channel, 1, 1) for _ in range(4))
        self.detail = DetailRefinement(channel) if detail_refinement else None

    def forward(self, image):
        decoded, shallow = self.decoder(self.backbone(image))
        logits = [head(feature) for head, feature in zip(self.heads, decoded)]
        if self.detail is not None:
            logits[0] = self.detail(shallow, decoded[0], logits[0])
        return tuple(resize(logit, image.shape[-2:]) for logit in logits)
