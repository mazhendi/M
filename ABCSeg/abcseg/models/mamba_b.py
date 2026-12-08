"""Approved B: local1/3/5 branches -> official Mamba -> gated FFN.

Official Mamba-1 selective SSM, not Mamba-2/3 or a custom recurrent substitute.
The same Mamba weights scan row-major/column-major sequences in both directions.
Each sequence is independent (batched); restored 2D outputs are averaged.
"""
import importlib
import torch
from torch import nn
from torch.nn import functional as F


def pack_directions(x):
    b,c,h,w=x.shape
    row=x.flatten(2).transpose(1,2)
    column=x.transpose(2,3).flatten(2).transpose(1,2)
    return torch.cat((row,column,row.flip(1),column.flip(1)),dim=0).contiguous()


def restore_directions(sequence,height,width):
    if sequence.shape[0]%4 or sequence.shape[1]!=height*width:
        raise ValueError('Expected four batched direction groups with H*W tokens')
    row,column,row_reverse,column_reverse=sequence.chunk(4,dim=0)
    b,_,c=row.shape
    row=row.transpose(1,2).reshape(b,c,height,width)
    row_reverse=row_reverse.flip(1).transpose(1,2).reshape(b,c,height,width)
    column=column.transpose(1,2).reshape(b,c,width,height).transpose(2,3)
    column_reverse=column_reverse.flip(1).transpose(1,2).reshape(b,c,width,height).transpose(2,3)
    return (row+column+row_reverse+column_reverse)/4


def projection(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.GroupNorm(8,cout),nn.GELU())


class Local135(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.branch1=nn.Sequential(nn.Conv2d(width,width,1,bias=False),nn.GroupNorm(8,width),nn.GELU())
        self.branch3=nn.Sequential(nn.Conv2d(width,width,3,padding=1,groups=width,bias=False),
                                   nn.GroupNorm(8,width),nn.GELU())
        self.branch5=nn.Sequential(nn.Conv2d(width,width,5,padding=2,groups=width,bias=False),
                                   nn.GroupNorm(8,width),nn.GELU())
        self.mix=projection(3*width,width)

    def forward(self,x):
        return x+self.mix(torch.cat((self.branch1(x),self.branch3(x),self.branch5(x)),1))


class GatedFFN(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.GroupNorm(8,width)
        self.expand=nn.Conv2d(width,4*width,1)
        self.local=nn.Conv2d(4*width,4*width,3,padding=1,groups=4*width)
        self.reduce=nn.Conv2d(2*width,width,1)

    def forward(self,x):
        value,gate=self.local(self.expand(self.norm(x))).chunk(2,1)
        return self.reduce(F.gelu(value)*gate)


class MambaB(nn.Module):
    def __init__(self,width):
        super().__init__()
        try:
            from mamba_ssm import Mamba
            importlib.import_module('selective_scan_cuda')
        except (ImportError,OSError,RuntimeError) as error:
            raise RuntimeError('Mamba B requires official mamba-ssm with selective_scan_cuda. '
                               'See MAMBA_B.md; there is no CPU/custom SSM fallback.') from error
        self.deep=projection(width,width);self.skip=projection(width,width)
        self.reduce=projection(2*width,width)
        self.local=Local135(width)
        self.norm=nn.LayerNorm(width)
        self.mamba=Mamba(d_model=width,d_state=16,d_conv=4,expand=2,use_fast_path=True)
        self.context_out=nn.Conv2d(width,width,1)
        self.ffn=GatedFFN(width)

    def forward(self,deep,skip):
        if not deep.is_cuda or not skip.is_cuda:
            raise RuntimeError('Official CUDA Mamba B must run on CUDA')
        deep=F.interpolate(deep,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        x=self.reduce(torch.cat((self.deep(deep),self.skip(skip)),1))
        x=self.local(x);h,w=x.shape[-2:]
        sequences=self.norm(pack_directions(x))
        context=self.mamba(sequences)
        context=restore_directions(context,h,w)
        x=x+self.context_out(context)
        return x+self.ffn(x)
