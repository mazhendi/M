"""Image-only PVTv2-B2 with four A, three B and one two-stage wavelet C.
Standard attention, weighted fusion and Haar transforms; efficacy/novelty unproven.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def resize(x,size):
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)


def projection(in_channels,out_channels):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,1,bias=False),
                         nn.GroupNorm(8,out_channels),nn.GELU())


class ScaleEnhancementA(nn.Module):
    """Native-shape local DW3 plus original-query / pooled-KV attention."""
    def __init__(self,channels,attention_dim=64,pool=4):
        super().__init__()
        self.norm=nn.GroupNorm(8,channels)
        self.local=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.GELU())
        self.query=nn.Linear(channels,attention_dim)
        self.context=nn.Linear(channels,attention_dim)
        self.attention=nn.MultiheadAttention(attention_dim,4,batch_first=True)
        self.context_out=nn.Linear(attention_dim,channels)
        self.fuse=nn.Conv2d(2*channels,channels,1)
        self.scale=nn.Parameter(torch.full((1,channels,1,1),1e-3))
        self.pool=pool

    def forward(self,x):
        z=self.norm(x);b,c,h,w=z.shape
        pooled=F.adaptive_avg_pool2d(z,(min(h,self.pool),min(w,self.pool)))
        q=self.query(z.flatten(2).transpose(1,2))
        kv=self.context(pooled.flatten(2).transpose(1,2))
        context=self.attention(q,kv,kv,need_weights=False)[0]
        context=self.context_out(context).transpose(1,2).reshape(b,c,h,w)
        return x+self.scale*self.fuse(torch.cat((self.local(z),context),1))


class CrossScaleFusionB(nn.Module):
    """Projected deep/skip → bounded channel weights → concat/refine + deep."""
    def __init__(self,deep_channels,skip_channels,width=128,weighted=True):
        super().__init__()
        self.deep=projection(deep_channels,width)
        self.skip=projection(skip_channels,width)
        self.weighted=weighted
        if weighted:
            self.weights=nn.Sequential(nn.Linear(2*width,max(16,width//2)),nn.GELU(),
                                       nn.Linear(max(16,width//2),2*width))
        self.refine=nn.Sequential(nn.Conv2d(2*width,width,3,padding=1,bias=False),
                                  nn.GroupNorm(8,width),nn.GELU())

    def forward(self,deep,skip):
        u=self.deep(resize(deep,skip.shape[-2:]))
        s=self.skip(skip)
        if self.weighted:
            scores=self.weights(torch.cat((u,s),1).mean((2,3)))
            weights=.25+.5*scores.reshape(u.shape[0],2,u.shape[1]).softmax(1)
            inputs=(u*weights[:,0,:,None,None],s*weights[:,1,:,None,None])
        else:
            inputs=(u,s)
        return u+self.refine(torch.cat(inputs,1))


class MultiGranularityA(nn.Module):
    """A-v2: DW3/DW5 local route, multigrid KV route, channel FFN.

    Each pool grid is clamped to input size; duplicate clamped grids are
    omitted. A scale embedding is added AFTER shared context projection.
    """
    def __init__(self,channels,attention_dim=64):
        super().__init__()
        self.norm=nn.GroupNorm(8,channels)
        self.local3=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels),nn.GELU())
        self.local5=nn.Sequential(nn.Conv2d(channels,channels,5,padding=2,groups=channels),nn.GELU())
        self.local_fuse=nn.Conv2d(2*channels,channels,1)
        self.query=nn.Linear(channels,attention_dim)
        self.context=nn.Linear(channels,attention_dim)
        self.scale_embedding=nn.Parameter(torch.empty(3,1,attention_dim))
        nn.init.normal_(self.scale_embedding,std=.02)
        self.attention=nn.MultiheadAttention(attention_dim,4,batch_first=True)
        self.context_out=nn.Linear(attention_dim,channels)
        self.fuse=nn.Conv2d(2*channels,channels,1)
        self.ffn=nn.Sequential(nn.GroupNorm(8,channels),nn.Conv2d(channels,2*channels,1),
                               nn.GELU(),nn.Conv2d(2*channels,channels,1))
        self.scale=nn.Parameter(torch.full((1,channels,1,1),1e-3))

    def context_tokens(self,z):
        h,w=z.shape[-2:];seen=set();tokens=[]
        for index,grid in enumerate((1,2,4)):
            size=(min(h,grid),min(w,grid))
            if size in seen:continue
            seen.add(size)
            pooled=F.adaptive_avg_pool2d(z,size).flatten(2).transpose(1,2)
            tokens.append(self.context(pooled)+self.scale_embedding[index])
        return torch.cat(tokens,dim=1)

    def forward(self,x):
        z=self.norm(x);b,c,h,w=x.shape
        local=self.local_fuse(torch.cat((self.local3(z),self.local5(z)),dim=1))
        q=self.query(z.flatten(2).transpose(1,2));kv=self.context_tokens(z)
        context=self.attention(q,kv,kv,need_weights=False)[0]
        context=self.context_out(context).transpose(1,2).reshape(b,c,h,w)
        fused=self.fuse(torch.cat((local,context),dim=1))
        return x+self.scale*(fused+self.ffn(fused))


class ChannelSpatialFusionB(CrossScaleFusionB):
    """B-v2: source-channel scores + source-spatial scores, then source softmax.

    Efficient factorization: channel[B,2,C,1,1] + spatial[B,2,1,H,W].
    Bounded full weights are[B,2,C,H,W], paired sources sum to one.
    """
    def __init__(self,deep_channels,skip_channels,width=128,weighted=True):
        super().__init__(deep_channels,skip_channels,width,weighted)
        if weighted:
            hidden=max(8,((width//4+7)//8)*8)
            self.spatial=nn.Sequential(nn.Conv2d(2*width,hidden,1,bias=False),
                                       nn.GroupNorm(8,hidden),nn.GELU(),
                                       nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),
                                       nn.GELU(),nn.Conv2d(hidden,2,1))

    def fusion_weights(self,u,s):
        joint=torch.cat((u,s),dim=1);b,c,h,w=u.shape
        channel=self.weights(joint.mean((2,3))).reshape(b,2,c,1,1)
        spatial=self.spatial(joint).reshape(b,2,1,h,w)
        return .25+.5*(channel+spatial).softmax(dim=1)

    def forward(self,deep,skip):
        u=self.deep(resize(deep,skip.shape[-2:]));s=self.skip(skip)
        if self.weighted:
            weight=self.fusion_weights(u,s)
            inputs=(u*weight[:,0],s*weight[:,1])
        else:
            inputs=(u,s)
        return u+self.refine(torch.cat(inputs,dim=1))


def haar_split(x):
    """Orthonormal separable2x2 transform. LH=column change, HL=row change.
    Replicate-pad bottom/right for odd input; inverse crops to original shape.
    """
    h,w=x.shape[-2:]
    if h%2 or w%2:
        x=F.pad(x,(0,w%2,0,h%2),mode='replicate')
    a,b=x[:,:,0::2,0::2],x[:,:,0::2,1::2]
    c,d=x[:,:,1::2,0::2],x[:,:,1::2,1::2]
    return ((a+b+c+d)/2,(-a+b-c+d)/2,(-a-b+c+d)/2,(a-b-c+d)/2),(h,w)


def haar_merge(bands,size):
    ll,lh,hl,hh=bands
    a=(ll-lh-hl+hh)/2;b=(ll+lh-hl-hh)/2
    c=(ll-lh+hl-hh)/2;d=(ll+lh+hl+hh)/2
    top=torch.stack((a,b),dim=-1).flatten(-2)
    bottom=torch.stack((c,d),dim=-1).flatten(-2)
    restored=torch.stack((top,bottom),dim=-2).flatten(-3,-2)
    return restored[...,:size[0],:size[1]]


class LocalResidual(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels),
                                nn.GroupNorm(8,channels),nn.Conv2d(channels,2*channels,1),nn.GELU(),
                                nn.Conv2d(2*channels,channels,1))
        self.scale=nn.Parameter(torch.full((1,channels,1,1),1e-3))

    def forward(self,x):
        return x+self.scale*self.body(x)


class WaveletReconstructionStage(nn.Module):
    """DWT/refine/IDWT preserves this stage's size; explicit resize then upsamples."""
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.low=LocalResidual(in_channels)
        self.high=nn.Sequential(nn.Conv2d(3*in_channels,3*in_channels,3,padding=1,groups=3*in_channels),
                                nn.GroupNorm(8,3*in_channels),nn.GELU(),
                                nn.Conv2d(3*in_channels,3*in_channels,1))
        self.gate=nn.Conv2d(in_channels,3*in_channels,1)
        self.high_scale=nn.Parameter(torch.full((1,3*in_channels,1,1),1e-3))
        self.main=nn.Sequential(projection(in_channels,out_channels),LocalResidual(out_channels))
        self.shortcut=nn.Conv2d(in_channels,out_channels,1)

    def forward(self,x,target_size):
        (ll,lh,hl,hh),size=haar_split(x)
        low=self.low(ll)
        high=torch.cat((lh,hl,hh),1)
        high=high+self.high_scale*self.gate(low).sigmoid()*self.high(high)
        reconstructed=haar_merge((low,*high.chunk(3,1)),size)
        return self.main(resize(reconstructed,target_size))+self.shortcut(resize(x,target_size))


class ProgressiveWaveletC(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.half_stage=WaveletReconstructionStage(width,64)
        self.full_stage=WaveletReconstructionStage(64,32)

    def forward(self,x,output_size):
        h,w=output_size
        return self.full_stage(self.half_stage(x,((h+1)//2,(w+1)//2)),(h,w))


class ImageABC(nn.Module):
    """Raw full-size logits: dual=(main,aux8); four=(main,aux16,aux8,aux4).
    region_refine=(region+detail_residual, region); region head at1/4.
    No text, external detector, MSP or mask-dependent feature gating.
    """
    def __init__(self,pretrained=None,width=128,use_a=True,use_b=True,use_c=True,
                 a_version="v1",b_version="v1",supervision="dual"):
        super().__init__()
        if width<8 or width%8:
            raise ValueError('width must be positive multiple of8')
        if a_version not in {"v1","v2"} or b_version not in {"v1","v2"}:
            raise ValueError("a_version and b_version must be v1 or v2")
        from lib.pvtv2 import pvt_v2_b2
        if supervision not in {"dual","four","region_refine"}:
            raise ValueError("supervision must be dual, four or region_refine")
        self.supervision=supervision
        self.backbone=pvt_v2_b2()
        if pretrained is not None:
            if not Path(pretrained).is_file(): raise FileNotFoundError(pretrained)
            weights=torch.load(pretrained,map_location='cpu',weights_only=True)
            weights={k:v for k,v in weights.items() if k not in {'head.weight','head.bias'}}
            self.backbone.load_state_dict(weights,strict=True)
        a_class=ScaleEnhancementA if a_version=="v1" else MultiGranularityA
        b_class=CrossScaleFusionB if b_version=="v1" else ChannelSpatialFusionB
        self.a=nn.ModuleList(a_class(c) if use_a else nn.Identity() for c in (64,128,320,512))
        self.seed=projection(512,width)
        self.b=nn.ModuleList(b_class(width,c,width,use_b) for c in (320,128,64))
        self.c=ProgressiveWaveletC(width) if use_c else None
        self.main_head=nn.Conv2d(32 if use_c else width,1,1)
        self.aux_head=nn.Conv2d(width,1,1)
        if supervision=="region_refine":
            # main_head predicts an additive detail residual; initially identity.
            nn.init.zeros_(self.main_head.weight)
            nn.init.zeros_(self.main_head.bias)
        if supervision=="four":
            self.aux_head16=nn.Conv2d(width,1,1)
            self.aux_head4=nn.Conv2d(width,1,1)

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or min(image.shape[-2:])<32:
            raise ValueError('Expected RGB NCHW, min size32')
        # Encoder stages remain unmodified: A acts on output branches only.
        features=[a(x) for a,x in zip(self.a,self.backbone(image))]
        d=self.seed(features[3])
        d=self.b[0](d,features[2])
        aux16=self.aux_head16(d) if self.supervision=="four" else None
        d=self.b[1](d,features[1])
        aux=self.aux_head(d) if self.supervision!="region_refine" else None
        d=self.b[2](d,features[0])
        if self.supervision=="region_refine":aux=self.aux_head(d)
        aux4=self.aux_head4(d) if self.supervision=="four" else None
        if self.c is not None: d=self.c(d,image.shape[-2:])
        main=resize(self.main_head(d),image.shape[-2:])
        if self.supervision=="region_refine":
            region=resize(aux,image.shape[-2:])
            return main+region,region
        if self.supervision=="four":
            return (main,resize(aux16,image.shape[-2:]),resize(aux,image.shape[-2:]),
                    resize(aux4,image.shape[-2:]))
        return main,resize(aux,image.shape[-2:])
