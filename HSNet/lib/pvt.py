"""HSNet ABC redesign: structure enhancement, multi-scale official Mamba and difference MLP.

PVTv2-B2 backbone from upstream HSNet. B uses the official mamba_ssm.Mamba
implementation with input-dependent selective state-space parameters and CUDA scan.
Legacy variants use four logits and equal-sum inference. The optional abc_cf
framework returns (final, coarse), with final-only inference and no MSP.
"""
import os
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from lib.pvtv2 import pvt_v2_b2
from lib.simple_c import CrossLevelFusion
from lib.abc_progressive import ProgressiveABCDecoder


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
            "simple_c": CrossLevelFusion,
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
                 use_a=True, use_b=True, use_c=True, fusion_variant="v3",
                 replace_csa=True, replace_hsc=True, msp=False, prediction_refinement=True, sam2_checkpoint=None, dual_dim=128):
        super().__init__()
        if fusion_variant == "dual_sam":
            if msp or not replace_csa or not replace_hsc or not prediction_refinement:
                raise ValueError('dual_sam does not accept legacy CSA/HSC/MSP/C switches')
            from lib.dual_sam import DualSAM
            self.native = DualSAM(checkpoint=sam2_checkpoint, dim=dual_dim)
            self.coarse_fine = True
            self.final_only = True
            return
        if fusion_variant in {"hsnet_wmc", "hsnet_wmc_parallel"}:
            if msp:
                raise ValueError("hsnet_wmc replaces MSP; do not enable msp")
            from lib.hsnet_wmc import HSNetWMC
            if fusion_variant == "hsnet_wmc_parallel":
                from lib.hsnet_wmc_parallel import HSNetWMCParallel
                model_class = HSNetWMCParallel
            else:
                model_class = HSNetWMC
            self.native = model_class(pretrained, replace_csa, replace_hsc, prediction_refinement)
            self.coarse_fine = False
            self.final_only = True
            return
        if fusion_variant == "hsnet_abc":
            if msp:
                raise ValueError("hsnet_abc replaces MSP with C; do not use msp=True")
            from lib.hsnet_abc import HSNetABC
            self.native = HSNetABC(pretrained, replace_csa, replace_hsc, prediction_refinement)
            self.coarse_fine = False
            self.final_only = True
            return
        if fusion_variant in {"hsnet_replace", "hsnet_reference"}:
            from lib.hsnet_replace import NativeHSNet
            reference = fusion_variant == "hsnet_reference"
            self.native = NativeHSNet(pretrained=pretrained,
                replace_csa=False if reference else replace_csa,
                replace_hsc=False if reference else replace_hsc,
                msp=True if reference else msp)
            self.coarse_fine = False
            self.final_only = not self.native.msp
            return
        if channel < 8 or channel % 8:
            raise ValueError("channel must be a positive multiple of 8")
        if fusion_variant not in {"v3", "r2", "msmlp", "abc_cf", "abc_cf_p2", "simple_c", "abc_progressive"}:
            raise ValueError("fusion_variant must be v3, r2, msmlp, abc_cf, abc_cf_p2, simple_c, or abc_progressive")
        self.backbone = pvt_v2_b2()
        if pretrained is not None and os.path.isfile(pretrained):
            weights = torch.load(pretrained, map_location="cpu", weights_only=True)
            weights = {key: value for key, value in weights.items()
                       if key not in {"head.weight", "head.bias"}}
            self.backbone.load_state_dict(weights, strict=True)
        elif pretrained is not None:
            warnings.warn("Backbone checkpoint absent; using random initialization.", stacklevel=2)
        self.final_only = fusion_variant in {"simple_c", "abc_progressive"}
        self.coarse_fine = fusion_variant in {"abc_cf", "abc_cf_p2"}
        if self.coarse_fine:
            self.decoder = CoarseFineDecoder(
                channel, use_a, use_b, use_c, progressive=fusion_variant == "abc_cf_p2")
        else:
            self.decoder = (ProgressiveABCDecoder(channel, use_a, use_b, use_c)
                            if fusion_variant == "abc_progressive" else
                            Decoder(channel, use_a, use_b, use_c, fusion_variant))
            self.heads = nn.ModuleList(nn.Conv2d(channel, 1, 1) for _ in range(4))

    def forward(self, image):
        if hasattr(self, "native"):
            return self.native(image)
        decoded = self.decoder(self.backbone(image))
        if self.coarse_fine:
            return tuple(resize(logit, image.shape[-2:]) for logit in decoded)
        return tuple(resize(head(feature), image.shape[-2:])
                     for head, feature in zip(self.heads, decoded))





class LocalStructureEncoding(nn.Module):
    """A: two local depthwise paths with an unmodified residual path."""
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width))
        self.direction = nn.Sequential(
            nn.Conv2d(width, width, (1, 5), padding=(0, 2), groups=width), nn.GELU(),
            nn.Conv2d(width, width, (5, 1), padding=(2, 0), groups=width))
        self.project = nn.Conv2d(2 * width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), 1e-3))

    def forward(self, x):
        return x + self.scale * self.project(torch.cat((self.local(x), self.direction(x)), 1))


class NativeMambaStream(nn.Module):
    """Official Mamba-1, row-major tokens, independent weights per stream."""
    def __init__(self, width):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as error:
            raise ImportError("abc_cf B requires official mamba-ssm/CUDA; use_b=False is an explicit ablation.") from error
        self.norm = nn.LayerNorm(width)
        self.mamba = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        self.project = nn.Conv2d(width, width, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = self.norm(x.flatten(2).transpose(1, 2)).contiguous()
        y = self.mamba(tokens).transpose(1, 2).reshape(b, c, h, w)
        return self.project(y)


class CrossScaleContextExchange(nn.Module):
    """B: synchronous exchange from original inputs, then two native-scale streams.

    Fine receives upsampled coarse; coarse receives pooled fine. No serial edge
    between fusion boxes, no scale-selection gate and no custom SSM substitute.
    """
    def __init__(self, width, use_mamba=True):
        super().__init__()
        self.fine_fuse = nn.Conv2d(2 * width, width, 1)
        self.coarse_fuse = nn.Conv2d(2 * width, width, 1)
        self.fine = NativeMambaStream(width) if use_mamba else nn.Identity()
        self.coarse = NativeMambaStream(width) if use_mamba else nn.Identity()

    def forward(self, fine, coarse):
        up = resize(coarse, fine.shape[-2:])
        down = F.adaptive_avg_pool2d(fine, coarse.shape[-2:])
        fine_joint = self.fine_fuse(torch.cat((fine, up), 1))
        coarse_joint = self.coarse_fuse(torch.cat((coarse, down), 1))
        return fine + self.fine(fine_joint), coarse + self.coarse(coarse_joint)


class MultiSourceDetailReconstruction(nn.Module):
    """C: three-source fusion, two feature branches and a coarse-logit bypass.

    Resolves the figure's abstract correction boxes as branch output tensors.
    Coarse logits are raw (no sigmoid); no cross modulation or prediction mask.
    """
    def __init__(self, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.joint = nn.Conv2d(2 * width + 1, width, 1)
            self.detail = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, groups=width),
                nn.Conv2d(width, width, 1))
            self.context = SpatialMLP(width, apply_layer_scale=False)
            self.fuse = nn.Conv2d(2 * width, width, 1)
            self.logit_head = nn.Conv2d(width, 1, 1)
            # Small nonzero weights keep initial correction modest and permit
            # gradients into both branches on the first optimization step.
            nn.init.normal_(self.logit_head.weight, std=1e-3)
            nn.init.zeros_(self.logit_head.bias)

    def forward(self, detail, region, coarse):
        size = detail.shape[-2:]
        base = resize(coarse, size)
        if not self.enabled:
            return base
        z = self.joint(torch.cat((detail, resize(region, size), base), 1))
        correction = self.fuse(torch.cat((self.detail(z), self.context(z)), 1))
        return base + self.logit_head(correction)


class CoarseFineDecoder(nn.Module):
    """Candidate topology: A@1/4, B@(1/8,1/16) then B@(1/16,1/32), C@1/4.

    Outputs (final, coarse), independently supervised; final only at inference.
    use_b=False bypasses the entire B exchanges (no Mamba dependency).
    """
    def __init__(self, width, use_a=True, use_b=True, use_c=True, progressive=False):
        super().__init__()
        self.projections = nn.ModuleList(conv_norm(c, width) for c in (64, 128, 320, 512))
        self.structure = LocalStructureEncoding(width) if use_a and use_c else nn.Identity()
        self.exchanges = nn.ModuleList(CrossScaleContextExchange(width) for _ in range(2)) if use_b else nn.ModuleList()
        self.aggregate = conv_norm(3 * width, width, 3)
        self.coarse_head = nn.Conv2d(width, 1, 1)
        self.refine = MultiSourceDetailReconstruction(width, use_c)
        self.progressive = progressive
        # P2 changes only the recovery path. A, B, aggregation, auxiliary head,
        # two-output API and loss weighting retain the abc_cf definitions.
        if progressive:
            self.mid_refine = MultiSourceDetailReconstruction(width, use_c)

    def forward(self, features):
        f1, f2, f3, f4 = [p(x) for p, x in zip(self.projections, features)]
        if self.exchanges:
            f2, f3 = self.exchanges[0](f2, f3)
            f3, f4 = self.exchanges[1](f3, f4)
        region = self.aggregate(torch.cat((f2, resize(f3, f2.shape[-2:]), resize(f4, f2.shape[-2:])), 1))
        coarse = self.coarse_head(region)
        if self.progressive and not self.refine.enabled:
            # Exact no-C ablation: avoid an extra interpolation via 1/4,
            # which would otherwise change the returned coarse prediction.
            return coarse, coarse
        refined = self.mid_refine(f2, region, coarse) if self.progressive else coarse
        final = self.refine(self.structure(f1), region, refined)
        return final, coarse
