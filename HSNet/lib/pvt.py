"""HSNet ABC redesign: structure enhancement, multi-scale official Mamba and difference MLP.

PVTv2-B2 backbone from upstream HSNet. B uses the official mamba_ssm.Mamba
implementation with input-dependent selective state-space parameters and CUDA scan.
Four raw logits use equal-sum inference and four independent structure losses.
"""
import os
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from lib.pvtv2 import pvt_v2_b2


def resize(feature, size):
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)


def conv_norm(in_channels, out_channels, kernel=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class SemanticStructureEnhancement(nn.Module):
    """A: deep-semantic gating of directional and contextual shallow features."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Conv2d(width, width, 1)
        self.direction = nn.Sequential(
            nn.Conv2d(width, width, (1, 5), padding=(0, 2), groups=width),
            nn.GELU(),
            nn.Conv2d(width, width, (5, 1), padding=(2, 0), groups=width),
        )
        self.context = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GELU(),
            nn.Conv2d(width, width, 5, padding=2, groups=width),
        )
        self.cross_gate = nn.Conv2d(3 * width, 2 * width, 1)
        self.fuse = conv_norm(2 * width, width)

    def forward(self, shallow, deep):
        projected = self.project(shallow)
        directional = self.direction(projected)
        contextual = self.context(projected)
        semantic = resize(deep, shallow.shape[-2:])
        gate = self.cross_gate(torch.cat((directional, contextual, semantic), dim=1))
        direction_gate, context_gate = gate.sigmoid().chunk(2, dim=1)
        return projected + self.fuse(torch.cat(
            (directional * direction_gate, contextual * context_gate), dim=1
        ))


class StateSpaceScaleBranch(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=dilation,
                                 dilation=dilation, groups=width)
        self.norm = nn.LayerNorm(width)
        try:
            from mamba_ssm import Mamba
        except ImportError as error:
            raise ImportError(
                "Module B requires official mamba-ssm with its CUDA extensions. "
                "Install mamba-ssm in a compatible CUDA/PyTorch environment, "
                "or set use_b=False for a CPU ablation."
            ) from error
        self.ssm = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        self.project = nn.Conv2d(width, width, 1)

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        tokens = self.spatial(feature).flatten(2).transpose(1, 2)
        tokens = self.ssm(self.norm(tokens))
        restored = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        return self.project(restored)


class MultiScaleMamba(nn.Module):
    """B: symmetric dilation-1/3 branches with independent official Mamba blocks."""
    def __init__(self, width):
        super().__init__()
        self.project = nn.Conv2d(width, width, 1)
        self.fine = StateSpaceScaleBranch(width, dilation=1)
        self.coarse = StateSpaceScaleBranch(width, dilation=3)
        self.fuse = conv_norm(2 * width, width)

    def forward(self, feature):
        projected = self.project(feature)
        return feature + self.fuse(torch.cat(
            (self.fine(projected), self.coarse(projected)), dim=1
        ))


class DifferenceMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.layers = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                    nn.Linear(2 * width, width))
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-3))

    def forward(self, difference):
        tokens = difference.permute(0, 2, 3, 1)
        correction = self.layers(self.norm(tokens)) * self.layer_scale
        return correction.permute(0, 3, 1, 2)


class BidirectionalDifferenceFusion(nn.Module):
    """C: opposite signed differences drive two independent pointwise MLPs."""
    def __init__(self, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.shallow_projection = nn.Conv2d(width, width, 1)
        self.deep_projection = nn.Conv2d(width, width, 1)
        self.shallow_mlp = DifferenceMLP(width) if enabled else None
        self.deep_mlp = DifferenceMLP(width) if enabled else None
        self.fuse = conv_norm(2 * width, width, 3)

    def forward(self, shallow, deep):
        shallow = self.shallow_projection(shallow)
        deep = self.deep_projection(resize(deep, shallow.shape[-2:]))
        if self.enabled:
            difference = shallow - deep
            corrected_shallow = shallow + self.shallow_mlp(difference)
            corrected_deep = deep + self.deep_mlp(-difference)
            return self.fuse(torch.cat((corrected_shallow, corrected_deep), dim=1))
        return self.fuse(torch.cat((shallow, deep), dim=1))


class SpatialConditionedMLP(nn.Module):
    """R2 C branch: own features and signed difference, then spatial channel MLP."""
    def __init__(self, width):
        super().__init__()
        self.condition = nn.Conv2d(2 * width, width, 1)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 2 * width)
        self.activation = nn.GELU()
        self.spatial = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width)
        self.compress = nn.Linear(2 * width, width)
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-3))

    def forward(self, feature, difference):
        conditioned = self.condition(torch.cat((feature, difference), dim=1))
        tokens = self.norm(conditioned.permute(0, 2, 3, 1))
        expanded = self.activation(self.expand(tokens)).permute(0, 3, 1, 2)
        spatial = self.spatial(expanded).permute(0, 2, 3, 1)
        return (self.compress(spatial) * self.layer_scale).permute(0, 3, 1, 2)


class SpatialConditionedFusion(nn.Module):
    """R2: symmetric content-conditioned spatial MLP residual corrections."""
    def __init__(self, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.shallow_projection = nn.Conv2d(width, width, 1)
        self.deep_projection = nn.Conv2d(width, width, 1)
        self.shallow_mlp = SpatialConditionedMLP(width) if enabled else None
        self.deep_mlp = SpatialConditionedMLP(width) if enabled else None
        self.fuse = conv_norm(2 * width, width, 3)

    def forward(self, shallow, deep):
        shallow = self.shallow_projection(shallow)
        deep = self.deep_projection(resize(deep, shallow.shape[-2:]))
        if self.enabled:
            difference = shallow - deep
            corrected_shallow = shallow + self.shallow_mlp(shallow, difference)
            corrected_deep = deep + self.deep_mlp(deep, -difference)
            return self.fuse(torch.cat((corrected_shallow, corrected_deep), dim=1))
        return self.fuse(torch.cat((shallow, deep), dim=1))


class Decoder(nn.Module):
    def __init__(self, width, use_a=True, use_b=True, use_c=True, fusion_variant="v3"):
        super().__init__()
        self.projections = nn.ModuleList(
            conv_norm(channels, width) for channels in (64, 128, 320, 512)
        )
        self.regional = MultiScaleMamba(width) if use_b else nn.Identity()
        self.structure = nn.ModuleList(
            SemanticStructureEnhancement(width) if use_a else nn.Identity()
            for _ in range(3)
        )
        fusion_class = {"v3": BidirectionalDifferenceFusion, "r2": SpatialConditionedFusion}[fusion_variant]
        self.fusion = nn.ModuleList(fusion_class(width, use_c) for _ in range(3))
        self.use_a = use_a
        self.use_c = use_c

    def forward(self, features):
        skips = [project(feature) for project, feature in zip(self.projections, features)]
        decoded = [self.regional(skips[-1])]
        for index in range(2, -1, -1):
            deep = decoded[-1]
            shallow = self.structure[index](skips[index], deep) if self.use_a else skips[index]
            result = self.fusion[index](shallow, deep)
            decoded.append(result)
        return tuple(reversed(decoded))


class HSNet(nn.Module):
    """Original HSNet() entry point and four full-resolution binary logit outputs.

    New ABC checkpoints require matching channel and module switches.
    Backbone weights use the upstream flat PVTv2-B2 state dictionary.
    """
    def __init__(self, channel=32, pretrained="./pretrained_pth/pvt_v2_b2.pth",
                 use_a=True, use_b=True, use_c=True, fusion_variant="v3"):
        super().__init__()
        if channel < 8 or channel % 8:
            raise ValueError("channel must be a positive multiple of 8")
        if fusion_variant not in {"v3", "r2"}:
            raise ValueError("fusion_variant must be 'v3' or 'r2'")
        self.backbone = pvt_v2_b2()
        if pretrained is not None and os.path.isfile(pretrained):
            weights = torch.load(pretrained, map_location="cpu", weights_only=True)
            weights = {key: value for key, value in weights.items()
                       if key not in {"head.weight", "head.bias"}}
            self.backbone.load_state_dict(weights, strict=True)
        elif pretrained is not None:
            warnings.warn("Backbone checkpoint absent; using random initialization.", stacklevel=2)
        self.decoder = Decoder(channel, use_a, use_b, use_c, fusion_variant)
        self.heads = nn.ModuleList(nn.Conv2d(channel, 1, 1) for _ in range(4))

    def forward(self, image):
        decoded = self.decoder(self.backbone(image))
        return tuple(resize(head(feature), image.shape[-2:])
                     for head, feature in zip(self.heads, decoded))


