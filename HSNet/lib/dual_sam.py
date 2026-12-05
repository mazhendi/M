"""Image-only dual encoder: official SAM2.1 Hiera-B+ + detail CNN.

New experimental architecture, not a trained model or a novelty claim.
SAM2/Hiera are imported from Meta's official package; retain their attribution.
"""
import os
import torch
from torch import nn
from torch.nn import functional as F


def resize(x,size):
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)


class LayerNorm2d(nn.Module):
    def __init__(self,c):
        super().__init__();self.norm=nn.LayerNorm(c)
    def forward(self,x):
        return self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)


class LocalAdapter(nn.Module):
    """A: LN/down/DW3/GELU/up/channel scale + untouched input."""
    def __init__(self,c):
        super().__init__();hidden=max(1,c//4)
        self.path=nn.Sequential(LayerNorm2d(c),nn.Conv2d(c,hidden,1),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),nn.GELU(),
            nn.Conv2d(hidden,c,1))
        self.scale=nn.Parameter(torch.full((1,c,1,1),1e-3))
    def forward(self,x):return x+self.scale*self.path(x)


class AdaptedStageEnd(nn.Module):
    """Wrap official BHWC stage-end block so A feeds the NEXT stage too."""
    def __init__(self,block,c):
        super().__init__();self.block=block;self.adapter=LocalAdapter(c)
    def forward(self,x):
        x=self.block(x)
        return self.adapter(x.permute(0,3,1,2)).permute(0,2,3,1)


class SAMGlobalEncoder(nn.Module):
    channels=(112,224,448,896)
    def __init__(self,checkpoint=None):
        super().__init__()
        try:
            from sam2.modeling.backbones.hieradet import Hiera
        except ImportError as exc:
            raise ImportError('Install official facebookresearch/sam2; no substitute encoder is used') from exc
        # Exact trunk configuration of configs/sam2.1/sam2.1_hiera_b+.yaml.
        self.trunk=Hiera(embed_dim=112,num_heads=2)
        if checkpoint is not None:
            if not os.path.isfile(checkpoint):raise FileNotFoundError(checkpoint)
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if not isinstance(state,dict) or 'model' not in state:
                raise ValueError('Expected official SAM2.1 checkpoint containing model state')
            prefix='image_encoder.trunk.'
            weights={k[len(prefix):]:v for k,v in state['model'].items() if k.startswith(prefix)}
            if not weights:raise ValueError('Checkpoint has no official SAM image_encoder.trunk weights')
            self.trunk.load_state_dict(weights,strict=True)
        # Freeze ONLY original parameters before inserting trainable adapters.
        self.trunk.requires_grad_(False)
        if list(reversed(self.trunk.channel_list))!=list(self.channels):
            raise RuntimeError('Unexpected Hiera feature widths')
        for index,c in zip(self.trunk.stage_ends,self.channels):
            self.trunk.blocks[index]=AdaptedStageEnd(self.trunk.blocks[index],c)

    def train(self,mode=True):
        super().train(mode)
        # Keep pretrained stochastic layers in eval; gradients still flow through
        # frozen later blocks to earlier A instances (DO NOT use no_grad here).
        self.trunk.eval()
        for index in self.trunk.stage_ends:
            self.trunk.blocks[index].adapter.train(mode)
        return self

    def forward(self,x):return self.trunk(x)


def conv_norm(ci,co,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(ci,co,k,stride,padding=k//2,bias=False),
                         nn.GroupNorm(8,co),nn.GELU())


class DetailStage(nn.Module):
    def __init__(self,ci,co):
        super().__init__();self.down=conv_norm(ci,co,stride=2)
        self.refine=nn.Sequential(nn.Conv2d(co,co,3,padding=1,groups=co),
                                 nn.GELU(),nn.Conv2d(co,co,1))
    def forward(self,x):
        x=self.down(x);return x+self.refine(x)


class DetailEncoder(nn.Module):
    channels=(32,64,128,256,256)
    def __init__(self):
        super().__init__();self.stages=nn.ModuleList(
            DetailStage(ci,co) for ci,co in zip((3,*self.channels[:-1]),self.channels))
    def forward(self,x):
        outputs=[]
        for stage in self.stages:x=stage(x);outputs.append(x)
        return outputs


class CrossEncoderInteraction(nn.Module):
    """B: semantic Q / detail KV, masked padded windows + raw-detail bypass."""
    def __init__(self,gc,lc,dim=128,heads=4,window=7):
        super().__init__()
        if dim%heads or window<1:raise ValueError('Invalid attention configuration')
        self.dim=dim;self.heads=heads;self.window=window
        self.gproj=nn.Conv2d(gc,dim,1);self.lproj=nn.Conv2d(lc,dim,1)
        self.gnorm=nn.LayerNorm(dim);self.lnorm=nn.LayerNorm(dim)
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim)
        self.out=nn.Linear(dim,dim)
        self.norm2=LayerNorm2d(dim)
        self.ffn=nn.Sequential(nn.Conv2d(dim,2*dim,1),nn.GELU(),nn.Conv2d(2*dim,dim,1))
        self.fuse=nn.Conv2d(2*dim,dim,1)

    def partition(self,x):
        b,c,h,w=x.shape;s=self.window
        ph=(-h)%s;pw=(-w)%s
        x=F.pad(x,(0,pw,0,ph));hp,wp=x.shape[-2:]
        return x.reshape(b,c,hp//s,s,wp//s,s).permute(0,2,4,3,5,1).reshape(-1,s*s,c),(b,h,w,hp,wp)

    def unpartition(self,x,shape):
        b,h,w,hp,wp=shape;s=self.window
        return x.reshape(b,hp//s,wp//s,s,s,self.dim).permute(0,5,1,3,2,4).reshape(b,self.dim,hp,wp)[...,:h,:w]

    def forward(self,g,l):
        if g.shape[0]!=l.shape[0] or g.shape[-2:]!=l.shape[-2:]:
            raise ValueError('B needs paired same-resolution encoder features')
        gp=self.gproj(g);lp=self.lproj(l)
        gt,shape=self.partition(gp);lt,_=self.partition(lp)
        # Mask padded KEY tokens, including for maps smaller than one window.
        valid=gp.new_ones((gp.shape[0],1,*gp.shape[-2:]))
        valid,_=self.partition(valid)
        mask=valid.squeeze(-1).bool()[:,None,None,:]
        q=self.q(self.gnorm(gt));ln=self.lnorm(lt)
        k=self.k(ln);v=self.v(ln)
        n,t,_=q.shape;hd=self.dim//self.heads
        def heads(x):return x.reshape(n,t,self.heads,hd).transpose(1,2)
        context=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),attn_mask=mask,dropout_p=0.)
        context=self.out(context.transpose(1,2).reshape(n,t,self.dim))
        z=gp+self.unpartition(context,shape)
        z=z+self.ffn(self.norm2(z))
        return self.fuse(torch.cat((z,lp),1))


class DecoderStage(nn.Module):
    def __init__(self,inputs,dim):
        super().__init__();self.fuse=nn.Sequential(conv_norm(inputs,dim,1),conv_norm(dim,dim))
    def forward(self,*features):
        size=features[-1].shape[-2:]
        return self.fuse(torch.cat([resize(x,size) for x in features],1))


class DetailReconstruction(nn.Module):
    """C: two feature paths, feature residual, then additive raw-logit repair."""
    def __init__(self,dc,lc,dim=32):
        super().__init__()
        self.dproj=nn.Conv2d(dc,dim,1);self.lproj=nn.Conv2d(lc,dim,1)
        self.input_fuse=nn.Conv2d(2*dim+1,dim,1)
        self.region=nn.Sequential(nn.Conv2d(dim,dim,5,padding=2,groups=dim),
                                  nn.GELU(),nn.Conv2d(dim,dim,1))
        self.detail=nn.Sequential(nn.Conv2d(dim,dim,3,padding=1,groups=dim),
                                  nn.GELU(),nn.Conv2d(dim,dim,3,padding=1,groups=dim))
        self.fuse=nn.Conv2d(2*dim,dim,1);self.head=nn.Conv2d(dim,1,1)
    def forward(self,d,l,pc):
        size=l.shape[-2:];pc=resize(pc,size)
        u=self.input_fuse(torch.cat((resize(self.dproj(d),size),self.lproj(l),pc),1))
        z=u+self.fuse(torch.cat((self.region(u),self.detail(u)),1))
        return pc+self.head(z)


class DualSAM(nn.Module):
    """Returns (final,coarse) raw logits at original input size.

    Input: ImageNet-normalized RGB BCHW with sides divisible by32.
    Encoder injection is an explicit testing seam, never a production fallback.
    """
    def __init__(self,checkpoint=None,dim=128,global_encoder=None):
        super().__init__()
        if dim<8 or dim%8:raise ValueError('Decoder dim must be a positive multiple of8')
        self.global_encoder=SAMGlobalEncoder(checkpoint) if global_encoder is None else global_encoder
        self.detail_encoder=DetailEncoder()
        gs=self.global_encoder.channels;ls=self.detail_encoder.channels
        self.b3=CrossEncoderInteraction(gs[2],ls[3],dim)
        self.b4=CrossEncoderInteraction(gs[3],ls[4],dim)
        # Detail inputs bypass B as well, so semantic queries are not a bottleneck.
        self.seed=DecoderStage(dim+ls[4],dim)
        self.d3=DecoderStage(2*dim+ls[3],dim)
        self.d2=DecoderStage(dim+gs[1]+ls[2],dim)
        self.d1=DecoderStage(dim+gs[0]+ls[1],dim)
        self.coarse=nn.Conv2d(dim,1,1)
        self.c=DetailReconstruction(dim,ls[0],dim=32)

    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or any(v%32 for v in x.shape[-2:]):
            raise ValueError('Expected ImageNet-normalized RGB BCHW, H/W divisible by32')
        g=self.global_encoder(x);l=self.detail_encoder(x)
        if len(g)!=4 or any(z.shape[-2:]!=l[i+1].shape[-2:] for i,z in enumerate(g)):
            raise RuntimeError('SAM/detail spatial feature pyramid mismatch')
        s3=self.b3(g[2],l[3]);s4=self.b4(g[3],l[4])
        seed=self.seed(s4,l[4])
        d3=self.d3(seed,s3,l[3]);d2=self.d2(d3,g[1],l[2]);d1=self.d1(d2,g[0],l[1])
        pc=self.coarse(d1);final=self.c(d1,l[0],pc)
        return resize(final,x.shape[-2:]),resize(pc,x.shape[-2:])
