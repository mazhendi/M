"""HSNet ABC redesign: structure enhancement, regional Mamba and spatial alignment.

PVTv2-B2 backbone from upstream HSNet. Mamba-style input-dependent selective
state-space recurrence follows Gu and Dao, Mamba (2023), arXiv:2312.00752.
The reference PyTorch scan works on CPU/CUDA without a custom extension.
"""
import math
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


class SelectiveStateSpace(nn.Module):
    """Mamba-style selective SSM on B,L,C sequences with shared directional weights."""

    def __init__(self, width, state_size=8):
        super().__init__()
        self.state_size = state_size
        self.input_projection = nn.Linear(width, 2 * width)
        self.sequence_conv = nn.Conv1d(width, width, 3, padding=2, groups=width)
        self.parameter_projection = nn.Linear(width, width + 2 * state_size, bias=False)
        self.delta_bias = nn.Parameter(torch.full((width,), -3.0))
        self.a_log = nn.Parameter(torch.arange(1, state_size + 1).float().log().repeat(width, 1))
        self.skip = nn.Parameter(torch.ones(width))
        self.output_projection = nn.Linear(width, width)

    def forward(self, tokens):
        source_dtype = tokens.dtype
        value, gate = self.input_projection(tokens).chunk(2, dim=-1)
        length = tokens.shape[1]
        value = F.silu(self.sequence_conv(value.transpose(1, 2))[..., :length].transpose(1, 2))
        parameters = self.parameter_projection(value).float()
        delta, input_state, output_state = torch.split(
            parameters, (value.shape[-1], self.state_size, self.state_size), dim=-1
        )
        delta = F.softplus(delta + self.delta_bias.float())
        decay = -self.a_log.float().exp()
        value = value.float()
        state = value.new_zeros(value.shape[0], value.shape[2], self.state_size)
        outputs = []
        for index in range(length):
            step = delta[:, index, :, None]
            state = (step * decay).exp() * state + (
                step * input_state[:, index, None, :] * value[:, index, :, None]
            )
            outputs.append(
                (state * output_state[:, index, None, :]).sum(-1)
                + self.skip.float() * value[:, index]
            )
        result = torch.stack(outputs, dim=1) * F.silu(gate.float())
        return self.output_projection(result.to(source_dtype))


class RegionalContinuityMamba(nn.Module):
    """B: four parallel region scans modulate the unpooled pixel pathway."""

    def __init__(self, width, region_stride=2, max_grid=16):
        super().__init__()
        self.region_stride = region_stride
        self.max_grid = max_grid
        self.norm = nn.LayerNorm(width)
        self.scan = SelectiveStateSpace(width)
        self.merge = nn.LayerNorm(width)
        self.pixel = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            conv_norm(width, width),
        )
        self.affine = nn.Conv2d(width, 2 * width, 1)
        self.output = conv_norm(width, width)

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        grid_h = min(self.max_grid, max(1, math.ceil(height / self.region_stride)))
        grid_w = min(self.max_grid, max(1, math.ceil(width / self.region_stride)))
        regions = F.adaptive_avg_pool2d(feature, (grid_h, grid_w))
        horizontal = regions.flatten(2).transpose(1, 2)
        vertical = regions.transpose(2, 3).flatten(2).transpose(1, 2)
        sequences = torch.cat(
            (horizontal, horizontal.flip(1), vertical, vertical.flip(1)), dim=0
        )
        forward_h, reverse_h, forward_v, reverse_v = self.scan(
            self.norm(sequences)
        ).chunk(4, dim=0)
        merged_h = (forward_h + reverse_h.flip(1)).transpose(1, 2).reshape(
            batch, channels, grid_h, grid_w
        )
        merged_v = (forward_v + reverse_v.flip(1)).transpose(1, 2).reshape(
            batch, channels, grid_w, grid_h
        ).transpose(2, 3)
        merged = (merged_h + merged_v) / 4
        merged = self.merge(merged.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        gamma, beta = self.affine(resize(merged, (height, width))).chunk(2, dim=1)
        return feature + self.output((1 + gamma) * self.pixel(feature) + beta)


class CrossScaleSpatialAlignment(nn.Module):
    """C: local correspondence predicts bounded pixel-unit sampling offsets."""

    def __init__(self, width, max_offset=2.0):
        super().__init__()
        self.max_offset = max_offset
        self.query = nn.Conv2d(width, width, 1)
        self.key = nn.Conv2d(width, width, 1)
        self.offset = nn.Conv2d(9, 2, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.fuse = conv_norm(2 * width, width, 3)

    def forward(self, shallow, deep):
        batch, channels, height, width = shallow.shape
        context = resize(deep, (height, width))
        query = self.query(shallow)
        key = self.key(context)
        neighbors = F.unfold(key, 3, padding=1).reshape(batch, channels, 9, height, width)
        correlation = (query.unsqueeze(2) * neighbors).sum(1) / math.sqrt(channels)
        valid = F.unfold(key.new_ones(1, 1, height, width), 3, padding=1)
        valid = valid.reshape(1, 9, height, width).bool()
        weights = correlation.masked_fill(~valid, float("-inf")).softmax(dim=1)
        offsets = self.max_offset * self.offset(weights).tanh()
        # align_corners=False: pixel centers and offsets both use width/height.
        rows = (torch.arange(height, device=shallow.device, dtype=torch.float32) + 0.5) * 2 / height - 1
        columns = (torch.arange(width, device=shallow.device, dtype=torch.float32) + 0.5) * 2 / width - 1
        grid_y, grid_x = torch.meshgrid(rows, columns, indexing="ij")
        base = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        scale = offsets.new_tensor((2 / width, 2 / height)).view(1, 1, 1, 2)
        grid = base + offsets.permute(0, 2, 3, 1).float() * scale
        aligned = F.grid_sample(
            context.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).to(context.dtype)
        return self.fuse(torch.cat((shallow, aligned), dim=1))


class Decoder(nn.Module):
    def __init__(self, width, use_a=True, use_b=True, use_c=True):
        super().__init__()
        self.projections = nn.ModuleList(
            conv_norm(channels, width) for channels in (64, 128, 320, 512)
        )
        self.regional = RegionalContinuityMamba(width) if use_b else nn.Identity()
        self.structure = nn.ModuleList(SemanticStructureEnhancement(width) for _ in range(3))
        self.alignment = nn.ModuleList(CrossScaleSpatialAlignment(width) for _ in range(3))
        self.use_a = use_a
        self.use_c = use_c

    def forward(self, features):
        skips = [project(feature) for project, feature in zip(self.projections, features)]
        decoded = [self.regional(skips[-1])]
        for index in range(2, -1, -1):
            deep = decoded[-1]
            shallow = self.structure[index](skips[index], deep) if self.use_a else skips[index]
            if self.use_c:
                result = self.alignment[index](shallow, deep)
            else:
                result = self.alignment[index].fuse(torch.cat(
                    (shallow, resize(deep, shallow.shape[-2:])), dim=1
                ))
            decoded.append(result)
        return tuple(reversed(decoded))


class HSNet(nn.Module):
    """Original HSNet() entry point and four full-resolution binary logit outputs.

    New ABC checkpoints require matching channel and module switches.
    Backbone weights use the upstream flat PVTv2-B2 state dictionary.
    """
    def __init__(self, channel=32, pretrained="./pretrained_pth/pvt_v2_b2.pth",
                 use_a=True, use_b=True, use_c=True):
        super().__init__()
        if channel < 8 or channel % 8:
            raise ValueError("channel must be a positive multiple of 8")
        self.backbone = pvt_v2_b2()
        if pretrained is not None and os.path.isfile(pretrained):
            weights = torch.load(pretrained, map_location="cpu", weights_only=True)
            weights = {key: value for key, value in weights.items()
                       if key not in {"head.weight", "head.bias"}}
            self.backbone.load_state_dict(weights, strict=True)
        elif pretrained is not None:
            warnings.warn("Backbone checkpoint absent; using random initialization.", stacklevel=2)
        self.decoder = Decoder(channel, use_a, use_b, use_c)
        self.heads = nn.ModuleList(nn.Conv2d(channel, 1, 1) for _ in range(4))

    def forward(self, image):
        decoded = self.decoder(self.backbone(image))
        return tuple(resize(head(feature), image.shape[-2:])
                     for head, feature in zip(self.heads, decoded))
