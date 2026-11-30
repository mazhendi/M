"""HSNet-PD research extension for the upstream HSNet PVTv2-B2 encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def resize(feature, size):
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)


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


class HSNetPD(nn.Module):
    """Return four full-resolution binary logits, finest scale first."""

    def __init__(self, pretrained=None, width=64, adaptive_fusion=True, detail_refinement=True):
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("width must be a positive multiple of 8")
        from lib.pvtv2 import pvt_v2_b2

        self.backbone = pvt_v2_b2()
        if pretrained is not None:
            weights = torch.load(pretrained, map_location="cpu", weights_only=True)
            encoder_weights = {key: value for key, value in weights.items() if key not in {"head.weight", "head.bias"}}
            self.backbone.load_state_dict(encoder_weights, strict=True)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, width, 1, bias=False), nn.GroupNorm(8, width))
            for channels in (64, 128, 320, 512)
        )
        self.fusions = nn.ModuleList(PyramidFusion(width, adaptive_fusion) for _ in range(3))
        self.heads = nn.ModuleList(nn.Conv2d(width, 1, 1) for _ in range(4))
        self.detail = DetailRefinement(width) if detail_refinement else None

    def forward(self, image):
        pyramid = [project(feature) for project, feature in zip(self.projections, self.backbone(image))]
        decoded = [pyramid[-1]]
        for fusion, skip in zip(self.fusions, reversed(pyramid[:-1])):
            decoded.append(fusion(skip, decoded[-1]))
        decoded.reverse()
        logits = [head(feature) for head, feature in zip(self.heads, decoded)]
        if self.detail is not None:
            logits[0] = self.detail(pyramid[0], decoded[0], logits[0])
        return tuple(resize(logit, image.shape[-2:]) for logit in logits)
