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


class SpatialMLP(nn.Module):
    """R2 branch: independent spatial channel MLP with LayerScale."""
    def __init__(self, width, dilation=1, apply_layer_scale=True):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 2 * width)
        self.activation = nn.GELU()
        self.spatial = nn.Conv2d(2 * width, 2 * width, 3, padding=dilation, dilation=dilation, groups=2 * width)
        self.compress = nn.Linear(2 * width, width)
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-3)) if apply_layer_scale else None

    def forward(self, feature):
        tokens = self.norm(feature.permute(0, 2, 3, 1))
        expanded = self.activation(self.expand(tokens)).permute(0, 3, 1, 2)
        spatial = self.spatial(expanded).permute(0, 2, 3, 1)
        correction = self.compress(spatial)
        if self.layer_scale is not None:
            correction = correction * self.layer_scale
        return correction.permute(0, 3, 1, 2)


class DualBranchSpatialMLPFusion(nn.Module):
    """R2: independent shallow/deep spatial MLP residuals, then concatenation."""
    def __init__(self, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.shallow_projection = nn.Conv2d(width, width, 1)
        self.deep_projection = nn.Conv2d(width, width, 1)
        self.shallow_mlp = SpatialMLP(width) if enabled else None
        self.deep_mlp = SpatialMLP(width) if enabled else None
        self.fuse = conv_norm(2 * width, width, 3)

    def forward(self, shallow, deep):
        shallow = self.shallow_projection(shallow)
        deep = self.deep_projection(resize(deep, shallow.shape[-2:]))
        if self.enabled:
            corrected_shallow = shallow + self.shallow_mlp(shallow)
            corrected_deep = deep + self.deep_mlp(deep)
            return self.fuse(torch.cat((corrected_shallow, corrected_deep), dim=1))
        return self.fuse(torch.cat((shallow, deep), dim=1))


class MultiScaleSpatialMLPFusion(nn.Module):
    """Two-input C with three parallel dilation-1/2/3 spatial MLPs.

    Joint feature U is the residual source. LayerScale is applied once, after
    concatenating and fusing the three branch outputs, matching the module figure.
    """
    def __init__(self, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.shallow_projection = nn.Conv2d(width, width, 1)
        self.deep_projection = nn.Conv2d(width, width, 1)
        self.joint_projection = nn.Conv2d(2 * width, width, 1)
        self.branches = nn.ModuleList(
            SpatialMLP(width, dilation=dilation, apply_layer_scale=False)
            for dilation in (1, 2, 3)
        ) if enabled else nn.ModuleList()
        self.fuse = conv_norm(3 * width, width) if enabled else nn.Identity()
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-3)) if enabled else None

    def forward(self, shallow, deep):
        shallow = self.shallow_projection(shallow)
        deep = self.deep_projection(resize(deep, shallow.shape[-2:]))
        joint = self.joint_projection(torch.cat((shallow, deep), dim=1))
        if not self.enabled:
            return joint
        multi_scale = torch.cat([branch(joint) for branch in self.branches], dim=1)
        correction = self.fuse(multi_scale)
        return joint + self.layer_scale.view(1, -1, 1, 1) * correction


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
        fusion_class = {
            "v3": BidirectionalDifferenceFusion,
            "r2": DualBranchSpatialMLPFusion,
            "msmlp": MultiScaleSpatialMLPFusion,
        }[fusion_variant]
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
        if fusion_variant not in {"v3", "r2", "msmlp"}:
            raise ValueError("fusion_variant must be v3, r2, or msmlp")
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



