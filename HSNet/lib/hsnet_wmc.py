"""Wavelet A / official Mamba B / per-pixel scale-QKV C candidate.

Uses upstream HSNet native widths with concatenation/residual skip fusion.
Standard wavelets,
Mamba, attention and FFNs require attribution; no accuracy/novelty claim.
"""
import torch
from torch import nn
from torch.nn import functional as F
from lib.hsnet_replace import NativeHSNet, ChannelNorm
from lib.abc_progressive import FourDirectionMamba


def haar_dwt(x):
    """Orthonormal 2D Haar, replicate-pad right/bottom for odd sizes.

    Subband order LL,LH,HL,HH. LH is high along width; HL high along height.
    Returns original size for exact inverse cropping.
    """
    size = x.shape[-2:]
    x = F.pad(x, (0, size[1] % 2, 0, size[0] % 2), mode='replicate')
    a,b,c,d = x[...,0::2,0::2],x[...,0::2,1::2],x[...,1::2,0::2],x[...,1::2,1::2]
    return ((a+b+c+d)*.5, (a-b+c-d)*.5,
            (a+b-c-d)*.5, (a-b-c+d)*.5), size


def haar_idwt(bands, size):
    ll,lh,hl,hh = bands
    a=(ll+lh+hl+hh)*.5
    b=(ll-lh+hl-hh)*.5
    c=(ll+lh-hl-hh)*.5
    d=(ll-lh-hl+hh)*.5
    top=torch.stack((a,b),-1).flatten(-2)
    bottom=torch.stack((c,d),-1).flatten(-2)
    out=torch.stack((top,bottom),-2).flatten(-3,-2)
    return out[..., :size[0], :size[1]]


class WaveletRefinement(nn.Module):
    """A: process all four subbands, IDWT, project, scaled input residual."""
    def __init__(self, channels):
        super().__init__()
        self.project=nn.Conv2d(channels,channels,1)
        self.branches=nn.ModuleList(nn.Conv2d(channels,channels,3,padding=d,
                    dilation=d,groups=channels) for d in (1,1,2,3))
        self.fuse=nn.Conv2d(channels,channels,1)
        self.scale=nn.Parameter(torch.full((1,channels,1,1),1e-2))

    def forward(self,x):
        bands,size=haar_dwt(self.project(x))
        processed=[op(band) for op,band in zip(self.branches,bands)]
        return x+self.scale*self.fuse(haar_idwt(processed,size))


class MambaReconstruction(nn.Module):
    """B: parallel Mamba/local paths, additive fusion residual, spatial FFN.

    Both residual nodes are ADDITIONS, correcting the generated diagram.
    Official four-direction Mamba weights are shared across directions in one
    stage and independent across stages. No CPU/linear-SSM fallback exists.
    """
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.project=nn.Conv2d(in_channels,out_channels,1)
        self.global_context=nn.Sequential(ChannelNorm(out_channels),FourDirectionMamba(out_channels))
        self.local=nn.Sequential(nn.Conv2d(out_channels,out_channels,3,padding=1,groups=out_channels),
                                 nn.GELU(),nn.Conv2d(out_channels,out_channels,1))
        self.fuse=nn.Conv2d(2*out_channels,out_channels,1)
        self.ffn=nn.Sequential(ChannelNorm(out_channels),nn.Conv2d(out_channels,2*out_channels,1),
             nn.Conv2d(2*out_channels,2*out_channels,3,padding=1,groups=2*out_channels),
             nn.GELU(),nn.Conv2d(2*out_channels,out_channels,1))

    def forward(self,deep):
        x=self.project(deep)
        z=x+self.fuse(torch.cat((self.global_context(x),self.local(x)),1))
        y=z+self.ffn(z)
        return F.interpolate(y,scale_factor=2,mode='bilinear',align_corners=True)


class ScaleAttentionPrediction(nn.Module):
    """C: four scale tokens PER PIXEL, attention residual then token FFN.

    Attends over length4, not H*W. Each native feature projects to dim64 then
    resizes to D1 resolution. Scale embeddings, pre-LN, four attention heads;
    mean four fused tokens -> new prediction head, not weighted logit averaging.
    Optional spatial chunking does not mix pixels or alter the math (dropout0).
    """
    def __init__(self,channels=(64,128,320,512),dim=64,heads=4,chunk_size=4096):
        super().__init__()
        if dim%heads:raise ValueError('Attention dim must be divisible by heads')
        self.projections=nn.ModuleList(nn.Conv2d(c,dim,1) for c in channels)
        self.scale_embedding=nn.Parameter(torch.empty(1,4,dim))
        nn.init.normal_(self.scale_embedding,std=.02)
        self.norm1=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True,dropout=0.)
        self.norm2=nn.LayerNorm(dim)
        self.ffn=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))
        self.head=nn.Conv2d(dim,1,1)
        self.chunk_size=chunk_size

    def interact(self,tokens):
        x=tokens+self.scale_embedding
        z=self.norm1(x)
        context,_=self.attn(z,z,z,need_weights=False)
        x=x+context
        return x+self.ffn(self.norm2(x))

    def forward(self,features):
        if len(features)!=4:raise ValueError('C needs four decoder feature maps')
        b=features[0].shape[0];h,w=features[0].shape[-2:]
        aligned=[F.interpolate(p(x),size=(h,w),mode='bilinear',align_corners=False)
                 for p,x in zip(self.projections,features)]
        # Stack gives B,C,H,4,W; permute gives B,H,W,4,C.
        tokens=torch.stack(aligned,3).permute(0,2,4,3,1).reshape(b*h*w,4,-1)
        # stack(dim3) is B,C,H,4,W; permute is B,H,W,4,C.
        step=self.chunk_size or tokens.shape[0]
        fused=torch.cat([self.interact(t).mean(1) for t in tokens.split(step,0)],0)
        spatial=fused.reshape(b,h,w,-1).permute(0,3,1,2).contiguous()
        return self.head(spatial)


class HSNetWMC(NativeHSNet):
    """Five raw logits (main,p1,p2,p3,p4); main only at inference.

    use_c=False uses mean of auxiliary logits. keep original CSA/HSC switches
    remain explicit controls, not silent approximations of Mamba.
    """
    def __init__(self,pretrained=None,replace_csa=True,replace_hsc=True,use_c=True):
        super().__init__(pretrained,replace_csa=False,replace_hsc=False,msp=False)
        if replace_csa:
            for name,c in [('hb1',320),('hb2',128),('hb3',64)]:
                setattr(self.decoder,name,WaveletRefinement(c))
        if replace_hsc:
            for name,ci,co in [('hs0',512,320),('hs1',320,128),('hs2',128,64)]:
                setattr(self.decoder,name,MambaReconstruction(ci,co))
        # Only the external skip connections change; A/B/C stay unchanged.
        self.decoder.skip_fusions=nn.ModuleList(
            nn.Conv2d(2*c,c,1) for c in (320,128,64))
        self.prediction_fusion=ScaleAttentionPrediction() if use_c else None

    def decode_features(self,encoded):
        """D_i = U_i + Conv1x1(cat(U_i, A_i(E_i))); B already upsamples."""
        e1,e2,e3,e4=encoded
        d4=self.decoder.transferlayer(e4)
        deep=d4
        decoded=[]
        for b,a,projection,skip in zip(
                (self.decoder.hs0,self.decoder.hs1,self.decoder.hs2),
                (self.decoder.hb1,self.decoder.hb2,self.decoder.hb3),
                self.decoder.skip_fusions,(e3,e2,e1)):
            up=b(deep)
            lateral=a(skip)
            if up.shape != lateral.shape:
                raise ValueError('Decoder and skip shapes must match before fusion')
            deep=up+projection(torch.cat((up,lateral),dim=1))
            decoded.append(deep)
        return (*reversed(decoded),d4)

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or any(v%32 for v in image.shape[-2:]):
            raise ValueError('Expected NCHW RGB with H,W divisible by32')
        features=self.decode_features(self.backbone(image))
        aux=[getattr(self,'out'+str(i))(z) for i,z in enumerate(features,1)]
        aux=tuple(F.interpolate(z,size=image.shape[-2:],mode='bilinear',align_corners=False) for z in aux)
        if self.prediction_fusion is None:
            main=torch.stack(aux).mean(0)
        else:
            main=F.interpolate(self.prediction_fusion(features),size=image.shape[-2:],
                               mode='bilinear',align_corners=False)
        return (main,*aux)
