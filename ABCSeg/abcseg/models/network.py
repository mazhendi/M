"""PVTv2-B2 with versioned legacy or adjacent-scale ABC decoding."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .pvtv2 import pvt_v2_b2


def resize(x,size):
    return F.interpolate(x,size=size,mode='bilinear',align_corners=False)


def project(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.GroupNorm(8,cout),nn.GELU())


class ScaleA(nn.Module):
    """Per-pixel softmax over three receptive fields; identity residual."""
    def __init__(self,width):
        super().__init__();hidden=width//2
        self.reduce=project(width,hidden)
        self.branches=nn.ModuleList(nn.Sequential(nn.Conv2d(hidden,hidden,k,padding=k//2,
                                          groups=hidden,bias=False),nn.GELU()) for k in (3,5,7))
        self.weights=nn.Conv2d(3*hidden,3,1)
        self.expand=nn.Conv2d(hidden,width,1)
        self.scale=nn.Parameter(torch.full((1,width,1,1),1e-3))

    def forward(self,x):
        z=self.reduce(x);branches=[m(z) for m in self.branches]
        weights=self.weights(torch.cat(branches,1)).softmax(1)
        mixed=sum(y*weights[:,i:i+1] for i,y in enumerate(branches))
        return x+self.scale*self.expand(mixed)


class ChannelB(nn.Module):
    """Q from current skip, K/V from resized deep feature; channel attention."""
    def __init__(self,width,heads=4):
        super().__init__();self.heads=heads
        self.skip_norm=nn.GroupNorm(8,width);self.deep_norm=nn.GroupNorm(8,width)
        self.q=nn.Conv2d(width,width,1);self.kv=nn.Conv2d(width,2*width,1)
        self.temperature=nn.Parameter(torch.ones(heads,1,1))
        self.out=nn.Conv2d(width,width,1)
        self.ffn=nn.Sequential(nn.GroupNorm(8,width),nn.Conv2d(width,2*width,1),
                               nn.GELU(),nn.Conv2d(2*width,width,1))
        self.gamma=nn.Parameter(torch.full((1,width,1,1),1e-3))
        self.fuse=project(2*width,width)

    def forward(self,deep,skip):
        deep=resize(deep,skip.shape[-2:]);b,c,h,w=skip.shape
        q=self.q(self.skip_norm(skip)).reshape(b,self.heads,c//self.heads,h*w)
        k,v=self.kv(self.deep_norm(deep)).chunk(2,1)
        k=k.reshape(b,self.heads,c//self.heads,h*w)
        v=v.reshape(b,self.heads,c//self.heads,h*w)
        q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1)
        attention=((q@k.transpose(-1,-2))*self.temperature).softmax(-1)
        z=skip+self.gamma*self.out((attention@v).reshape(b,c,h,w))
        z=z+self.gamma*self.ffn(z)
        return self.fuse(torch.cat((z,deep),1))


def conv_bn(width,kernel,padding):
    return nn.Sequential(nn.Conv2d(width,width,kernel,padding=padding,bias=False),nn.BatchNorm2d(width))


class RepDetail(nn.Module):
    """Branches are linear until their sum; fold eval BN into one 3x3 conv."""
    def __init__(self,width,deploy=False):
        super().__init__();self.width=width
        if deploy:self.reparam=nn.Conv2d(width,width,3,padding=1)
        else:
            self.square=conv_bn(width,3,1)
            self.horizontal=conv_bn(width,(1,3),(0,1))
            self.vertical=conv_bn(width,(3,1),(1,0))
            self.identity=nn.BatchNorm2d(width)
        self.activation=nn.GELU()

    def forward(self,x):
        if hasattr(self,'reparam'):return self.activation(self.reparam(x))
        return self.activation(self.square(x)+self.horizontal(x)+self.vertical(x)+self.identity(x))

    @staticmethod
    def fold(kernel,bias,bn):
        scale=bn.weight/(bn.running_var+bn.eps).sqrt()
        return kernel*scale[:,None,None,None],bn.bias+(bias-bn.running_mean)*scale

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self,'reparam'):return
        if self.training:raise RuntimeError('Call eval() before folding BN')
        kernels=[];biases=[]
        for name,pad in [('square',(0,0,0,0)),('horizontal',(0,0,1,1)),('vertical',(1,1,0,0))]:
            conv,bn=getattr(self,name);k,b=self.fold(conv.weight,torch.zeros_like(bn.bias),bn)
            kernels.append(F.pad(k,pad));biases.append(b)
        identity=torch.zeros_like(kernels[0]);indices=torch.arange(self.width,device=identity.device)
        identity[indices,indices,1,1]=1
        k,b=self.fold(identity,torch.zeros_like(self.identity.bias),self.identity)
        kernels.append(k);biases.append(b)
        self.reparam=nn.Conv2d(self.width,self.width,3,padding=1).to(k.device,k.dtype)
        self.reparam.weight.copy_(sum(kernels));self.reparam.bias.copy_(sum(biases))
        for name in ('square','horizontal','vertical','identity'):delattr(self,name)


class DetailC(nn.Module):
    def __init__(self,width,deploy=False):
        super().__init__();self.fuse=project(2*width,width);self.detail=RepDetail(width,deploy)
    def forward(self,region,shallow):
        return self.detail(self.fuse(torch.cat((resize(region,shallow.shape[-2:]),shallow),1)))


class ABCSeg(nn.Module):
    def __init__(self,width=64,deploy=False,pretrained=None,b_type="channel",topology="legacy"):
        super().__init__()
        if width<16 or width%16:raise ValueError('width must be a multiple of16, at least16')
        if topology not in ('legacy','adjacent','pairwise'):raise ValueError('topology must be legacy, adjacent or pairwise')
        self.topology=topology
        self.backbone=pvt_v2_b2()
        if pretrained:
            state=torch.load(Path(pretrained),map_location='cpu',weights_only=True)
            if 'state_dict' in state:state=state['state_dict']
            state={k:v for k,v in state.items() if k not in ('head.weight','head.bias')}
            self.backbone.load_state_dict(state,strict=True)
        self.projections=nn.ModuleList(project(c,width) for c in (64,128,320,512))
        # Ordinary adapters sit outside A; original A/B/C internals remain unchanged.
        if topology in ('adjacent','pairwise'):
            self.pair_fusions=nn.ModuleList(project(2*width,width) for _ in range(3))
        self.a=nn.ModuleList(ScaleA(width) for _ in range(3))
        if b_type=="channel":b_class=ChannelB
        elif b_type=="mamba":
            from .mamba_b import MambaB
            b_class=MambaB
        elif b_type=="ssm":
            from .ssm_b import SSMB
            b_class=SSMB
        else:raise ValueError('b_type must be channel, mamba or ssm')
        self.b=nn.ModuleList(b_class(width) for _ in range(3 if topology=='adjacent' else 2))
        self.c=DetailC(width,deploy)
        self.main_head=nn.Conv2d(width,1,1);self.aux_head=nn.Conv2d(width,1,1)

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or min(image.shape[-2:])<64:
            raise ValueError('Expected NCHW RGB, both dimensions at least64')
        features=[p(x) for p,x in zip(self.projections,self.backbone(image))]
        f1,f2,f3,f4=features
        if self.topology in ('adjacent','pairwise'):
            # Three independent adjacent pairs: F1F2@1/4, F2F3@1/8, F3F4@1/16.
            pairs=[fuse(torch.cat((shallow,resize(deep,shallow.shape[-2:])),1))
                   for fuse,shallow,deep in zip(self.pair_fusions,features[:-1],features[1:])]
            g12,g23,g34=[a(x) for a,x in zip(self.a,pairs)]
            if self.topology=='pairwise':
                fine=self.b[0](g23,g12)   # G12 + G23 -> 1/4
                coarse=self.b[1](g34,g23) # G23 + G34 -> 1/8 (parallel)
                final=self.main_head(self.c(coarse,fine))
                aux=self.aux_head(coarse)
                return resize(final,image.shape[-2:]),resize(aux,image.shape[-2:])
            d3=self.b[0](f4,g34)
            d2=self.b[1](d3,g23)  # auxiliary head stays at 1/8
            region=self.b[2](d2,g12)  # final B runs at 1/4
        else:
            f2,f3,f4=[a(x) for a,x in zip(self.a,(f2,f3,f4))]
            d3=self.b[0](f4,f3);d2=self.b[1](d3,f2)
            region=d2
        final=self.main_head(self.c(region,f1));aux=self.aux_head(d2)
        return resize(final,image.shape[-2:]),resize(aux,image.shape[-2:])

    def switch_to_deploy(self):
        self.c.detail.switch_to_deploy()
        return self
