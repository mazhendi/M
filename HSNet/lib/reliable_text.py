"""Text-optional HSNet residual adapter; design hypothesis, not proven novelty.

A: foreground/text cosine map with masked region supervision.
B: word-conditioned candidate + sample-level utility selector.
C: unchanged original visual detail decoder (not a claimed novel block).
"""
import torch
from torch import nn
from torch.nn import functional as F
from lib.hsnet_replace import NativeHSNet


def up(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ReliableTextHSNet(nn.Module):
    def __init__(self, pretrained=None, text_dim=512, width=128, msp=False,
                 freeze_visual=True, text_dropout=.2):
        super().__init__()
        if width < 4 or width % 4 or not 0 <= text_dropout <= 1:
            raise ValueError('width must be divisible by 4; dropout in [0,1]')
        self.visual = NativeHSNet(pretrained, replace_csa=False, replace_hsc=False, msp=msp)
        self.msp, self.freeze_visual = msp, freeze_visual
        self.text_dim, self.text_dropout = text_dim, text_dropout
        self.image_projection = nn.Sequential(nn.Conv2d(320, width, 1), nn.GroupNorm(4,width), nn.GELU())
        self.word_projection = nn.Linear(text_dim, width)
        self.region_projection = nn.Conv2d(width, width, 1)
        self.sentence_projection = nn.Linear(width, width)
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.correction = nn.Sequential(nn.Conv2d(2*width+1, width, 1), nn.GroupNorm(4,width), nn.GELU(),
                                        nn.Conv2d(width,width,3,padding=1,groups=width),nn.GELU(),
                                        nn.Conv2d(width,1,1))
        nn.init.normal_(self.correction[-1].weight, std=1e-3)
        nn.init.zeros_(self.correction[-1].bias)
        self.selector = nn.Sequential(nn.Linear(2*width+3,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.selector[-1].weight)
        nn.init.constant_(self.selector[-1].bias,-2.)
        self.set_visual_frozen(freeze_visual)

    def set_visual_frozen(self, frozen=True):
        self.freeze_visual = frozen
        self.visual.requires_grad_(not frozen)
        if frozen:
            self.visual.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_visual:
            self.visual.eval()  # BN statistics and dropout must stay frozen too.
        return self

    def load_visual(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        state = state.get('model', state)
        if any(k.startswith('visual.') for k in state):
            state = {k[len('visual.'):]:v for k,v in state.items() if k.startswith('visual.')}
        elif any(k.startswith('native.') for k in state):
            state = {k[len('native.'):]:v for k,v in state.items() if k.startswith('native.')}
        self.visual.load_state_dict(state, strict=True)

    def _visual_forward(self, image):
        if any(s % 32 for s in image.shape[-2:]):
            raise ValueError('Original HSNet requires input divisible by 32')
        decoded = self.visual.decoder(self.visual.backbone(image))
        logits = [getattr(self.visual,'out'+str(i))(z) for i,z in enumerate(decoded,1)]
        if self.msp:
            pooled = [self.visual.pooling(getattr(self.visual,'bn_dc'+str(i))(
                getattr(self.visual,'dc'+str(i))(z))) for i,z in enumerate(decoded,1)]
            coeff = self.visual.sigmoid(self.visual.fc2(self.visual.relu(self.visual.fc1(sum(pooled).flatten(1)))))
            logits = [z * coeff[:,i,None,None,None] for i,z in enumerate(logits)]
        heads = tuple(up(z,image.shape[-2:]) for z in logits)
        return decoded[2], heads, sum(heads) if self.msp else heads[0]

    def forward(self, image, text_tokens=None, token_valid=None, text_valid=None):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_visual):
            feature, heads, base = self._visual_forward(image)
        batch = image.shape[0]
        active = torch.zeros(batch,device=image.device,dtype=torch.bool)
        delta = torch.zeros_like(base)
        gate = base.new_zeros(batch)
        gate_logits = base.new_zeros(batch)
        match = base.new_zeros(batch,1,*feature.shape[-2:])
        if text_tokens is not None:
            if text_tokens.ndim != 3 or text_tokens.shape[0] != batch or text_tokens.shape[2] != self.text_dim:
                raise ValueError('Incorrect text token shape')
            if token_valid is None or token_valid.shape != text_tokens.shape[:2]:
                raise ValueError('Incorrect token mask shape')
            valid = token_valid.to(device=image.device,dtype=torch.bool)
            active = valid.any(1)
            if text_valid is not None:
                if text_valid.shape != (batch,):
                    raise ValueError('Incorrect whole-text validity shape')
                active &= text_valid.to(image.device).bool()
            if self.training and self.text_dropout:
                active &= torch.rand(batch,device=image.device) >= self.text_dropout
            idx = active.nonzero(as_tuple=True)[0]
            if idx.numel():
                valid = valid[idx]
                tokens = text_tokens.to(device=image.device,dtype=feature.dtype)[idx]
                tokens = tokens.masked_fill(~valid[...,None],0)
                words = self.word_projection(tokens).masked_fill(~valid[...,None],0)
                sentence = words.sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
                x = self.image_projection(feature[idx])
                r = F.normalize(self.region_projection(x),dim=1)
                t = F.normalize(self.sentence_projection(sentence),dim=1)
                evidence = (r*t[:,:,None,None]).sum(1,keepdim=True)/.1
                q = self.query_norm(x.flatten(2).transpose(1,2))
                attended = self.attention(q,words,words,key_padding_mask=~valid,need_weights=False)[0]
                attended = attended.transpose(1,2).reshape_as(x)
                correction = self.correction(torch.cat((x,attended,evidence.sigmoid()),1))
                stats = torch.cat((x.mean((2,3)),sentence,evidence.sigmoid().mean((2,3)),
                                   evidence.sigmoid().std((2,3),unbiased=False),correction.abs().mean((2,3))),1)
                # Utility supervision trains selector, not its feature producers.
                selected_logits = self.selector(stats.detach()).squeeze(1)
                gate_logits = gate_logits.index_copy(0,idx,selected_logits)
                gate = gate.index_copy(0,idx,selected_logits.sigmoid())
                delta = delta.index_copy(0,idx,up(correction,base.shape[-2:]))
                match = match.index_copy(0,idx,evidence)
        candidate = base + delta
        return {'final':base+gate[:,None,None,None]*delta, 'visual':base,
                'candidate':candidate, 'visual_heads':heads, 'match':match,
                'gate':gate,'gate_logits':gate_logits,'active':active}


def structure_per_sample(logits,mask):
    weight = 1+5*(F.avg_pool2d(mask,31,1,15)-mask).abs()
    bce = (F.binary_cross_entropy_with_logits(logits,mask,reduction='none')*weight).sum((1,2,3))/weight.sum((1,2,3))
    pred = logits.sigmoid()
    inter = (pred*mask*weight).sum((1,2,3))
    union = ((pred+mask)*weight).sum((1,2,3))
    return bce+1-(inter+1)/(union-inter+1)


def adapter_loss(output,mask,align_weight=.1,utility_weight=.1,candidate_weight=.5,temperature=.05):
    if temperature <= 0:
        raise ValueError('Utility temperature must be positive')
    active = output['active']
    base = structure_per_sample(output['visual'],mask)
    candidate = structure_per_sample(output['candidate'],mask)
    final = structure_per_sample(output['final'],mask)
    # Only training masks supply utility targets. No target/GT input in forward.
    utility_target = ((base-candidate).detach()/temperature).sigmoid()
    if not active.any():
        return None, {'active':0}  # Explicitly skip adapter update; not a fake loss.
    # Remove a narrow boundary band before downsampling its weights.
    binary = (mask > .5).float()
    dilated = F.max_pool2d(binary,5,1,2)
    eroded = 1-F.max_pool2d(1-binary,5,1,2)
    certain = (1-(dilated-eroded)).clamp(0,1)
    size = output['match'].shape[-2:]
    weight = F.interpolate(certain,size,mode='area')[active]
    target = F.interpolate(binary,size,mode='area')[active]
    region = F.binary_cross_entropy_with_logits(output['match'][active],target,reduction='none')
    # Normalize foreground and background separately to reduce size imbalance.
    pos,neg = weight*target,weight*(1-target)
    pos_loss = (region*pos).sum((1,2,3))/pos.sum((1,2,3)).clamp_min(1)
    neg_loss = (region*neg).sum((1,2,3))/neg.sum((1,2,3)).clamp_min(1)
    alignment = .5*(pos_loss+neg_loss).mean()
    utility = F.binary_cross_entropy_with_logits(output['gate_logits'][active],utility_target[active])
    loss = final[active].mean()+candidate_weight*candidate[active].mean()+align_weight*alignment+utility_weight*utility
    return loss, {'active':int(active.sum()),'alignment':float(alignment.detach()),
                  'utility':float(utility.detach()),'gate':float(output['gate'][active].mean().detach())}
