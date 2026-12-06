"""PVTv2-B2 + frozen CLIP word tokens; latest A/B/C proposal.

Standard components: CLIP (Radford et al., 2021), cross-attention and
multi-receptive-field depthwise convolutions. No efficacy/novelty claim.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class VisualTextRefinement(nn.Module):
    """A: T0 + Linear(Attention(Q=T0, K=V, V=V))."""
    def __init__(self, text_dim=512, visual_dim=512, width=128, heads=4, pool=4):
        super().__init__()
        self.text_projection = nn.Linear(text_dim, width)
        self.visual_projection = nn.Linear(visual_dim, width)
        self.pool = pool
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.output = nn.Linear(width, width)

    def forward(self, text, visual, token_valid, enabled=True):
        base = self.text_projection(text)
        if enabled:
            v = F.adaptive_avg_pool2d(visual, self.pool).flatten(2).transpose(1, 2)
            v = self.visual_projection(v)
            delta = self.attention(base, v, v, need_weights=False)[0]
            base = base + self.output(delta)
        return base.masked_fill(~token_valid.unsqueeze(-1), 0)


class WordRegionAssociation(nn.Module):
    """B: exact identity for invalid rows; never attend to an all-masked row."""
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.project = nn.Conv2d(width, width, 1)
        self.gate = nn.Conv2d(width, 1, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), 1e-3))

    def forward(self, x, text, token_valid, text_valid):
        active = text_valid.bool() & token_valid.any(1)
        indices = active.nonzero(as_tuple=True)[0]
        if not indices.numel():
            return x
        selected = x.index_select(0, indices)
        b, c, h, w = selected.shape
        q = self.norm(selected.flatten(2).transpose(1, 2))
        t = text.index_select(0, indices)
        padding = ~token_valid.index_select(0, indices)
        r = self.attention(q, t, t, key_padding_mask=padding, need_weights=False)[0]
        r = self.project(r.transpose(1, 2).reshape(b, c, h, w))
        updated = selected + self.scale * self.gate(r).sigmoid() * r
        return x.index_copy(0, indices, updated)


class MultiScaleReconstruction(nn.Module):
    """C: resize D to skip size, independent projections, 2c→3c split,
    DW3/d1 | DW5/d1 | DW3/d3, concat→1x1→+U. No text or gates.
    """
    def __init__(self, deep_dim, skip_dim, width=128):
        super().__init__()
        self.deep = nn.Conv2d(deep_dim, width, 1)
        self.skip = nn.Conv2d(skip_dim, width, 1)
        self.expand = nn.Conv2d(2 * width, 3 * width, 1)
        self.branches = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.Conv2d(width, width, 5, padding=2, groups=width),
            nn.Conv2d(width, width, 3, padding=3, dilation=3, groups=width),
        ])
        self.mix = nn.Conv2d(3 * width, width, 1)

    def forward(self, deep, skip):
        u = self.deep(resize(deep, skip.shape[-2:]))
        s = self.skip(skip)
        groups = self.expand(torch.cat((u, s), 1)).chunk(3, 1)
        return u + self.mix(torch.cat([op(z) for op, z in zip(self.branches, groups)], 1))


class TextPolypNet(nn.Module):
    """A once from raw F4; C3→B3→C2→B2→C1; aux AFTER B2.

    forward consumes cached frozen CLIP last_hidden_state, not pooled features.
    Returns (main_logits, aux_logits), both resized to image size, no sigmoid.
    """
    final_only = True
    coarse_fine = True

    def __init__(self, pretrained=None, text_dim=512, width=128, heads=4,
                 text_dropout=0.2, use_a=True):
        super().__init__()
        if width <= 0 or width % heads:
            raise ValueError('width must be positive and divisible by heads')
        if not 0 <= text_dropout <= 1:
            raise ValueError('text_dropout must be in [0,1]')
        from lib.pvtv2 import pvt_v2_b2
        self.backbone = pvt_v2_b2()
        if pretrained is not None:
            if not Path(pretrained).is_file():
                raise FileNotFoundError(pretrained)
            state = torch.load(pretrained, map_location='cpu', weights_only=True)
            state = {k: v for k, v in state.items() if k not in {'head.weight', 'head.bias'}}
            self.backbone.load_state_dict(state, strict=True)
        self.width, self.text_dim = width, text_dim
        self.text_dropout, self.use_a = text_dropout, use_a
        self.a = VisualTextRefinement(text_dim, 512, width, heads)
        self.seed = nn.Conv2d(512, width, 1)
        self.c3 = MultiScaleReconstruction(width, 320, width)
        self.c2 = MultiScaleReconstruction(width, 128, width)
        self.c1 = MultiScaleReconstruction(width, 64, width)
        self.b3 = WordRegionAssociation(width, heads)
        self.b2 = WordRegionAssociation(width, heads)
        self.main_head = nn.Conv2d(width, 1, 1)
        self.aux_head = nn.Conv2d(width, 1, 1)

    def forward(self, image, text_tokens=None, token_valid=None, text_valid=None):
        features = self.backbone(image)
        f1, f2, f3, f4 = features
        b = image.shape[0]
        refined = None
        if text_tokens is not None:
            if text_tokens.ndim != 3 or text_tokens.shape[0] != b or text_tokens.shape[2] != self.text_dim:
                raise ValueError('text_tokens must have shape [batch, length, text_dim]')
            if token_valid is None or token_valid.shape != text_tokens.shape[:2]:
                raise ValueError('token_valid must match [batch, length]')
            token_valid = token_valid.to(device=image.device, dtype=torch.bool)
            active = token_valid.any(1)
            if text_valid is not None:
                if text_valid.shape != (b,):
                    raise ValueError('text_valid must have shape [batch]')
                active = active & text_valid.to(device=image.device, dtype=torch.bool)
            if self.training and self.text_dropout:
                active = active & (torch.rand(b, device=image.device) >= self.text_dropout)
            # Sanitize disabled rows BEFORE A; NaN/garbage caches cannot leak.
            mask = token_valid & active[:, None]
            clean = text_tokens.to(device=image.device, dtype=f4.dtype).masked_fill(~mask[..., None], 0)
            refined = self.a(clean, f4, mask, enabled=self.use_a)
        d4 = self.seed(f4)
        d3 = self.c3(d4, f3)
        if refined is not None:
            d3 = self.b3(d3, refined, mask, active)
        d2 = self.c2(d3, f2)
        if refined is not None:
            d2 = self.b2(d2, refined, mask, active)
        aux = self.aux_head(d2)
        d1 = self.c1(d2, f1)
        return resize(self.main_head(d1), image.shape[-2:]), resize(aux, image.shape[-2:])
