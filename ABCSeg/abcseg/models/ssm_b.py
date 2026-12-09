"""Ordinary diagonal LTI-SSM B. No selective parameters, gates or FFN.

Zero-state recurrence h[t] = a*h[t-1] + b*u[t], y[t] = c*h[t] + D*u[t].
Stable continuous diagonal A is discretized with zero-order hold. Parameters
(including per-channel step) are learned but independent of input tokens.
The identical finite-length causal convolution is evaluated with padded FFTs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .mamba_b import Local135, projection, pack_directions, restore_directions


class DiagonalLTISSM(nn.Module):
    def __init__(self,width,state_size=16):
        super().__init__()
        if width<1 or state_size<1:raise ValueError('Positive width/state_size required')
        self.width=width;self.state_size=state_size
        self.log_rates=nn.Parameter(torch.arange(1,state_size+1).float().log().repeat(width,1))
        self.log_step=nn.Parameter(torch.full((width,),math.log(math.expm1(.05))))
        self.input_map=nn.Parameter(torch.randn(width,state_size)/math.sqrt(state_size))
        self.output_map=nn.Parameter(torch.randn(width,state_size)/math.sqrt(state_size))
        self.direct=nn.Parameter(torch.ones(width))

    def discrete_parameters(self,dtype):
        rates=self.log_rates.to(dtype).exp()
        step=F.softplus(self.log_step.to(dtype))[:,None]
        log_a=-step*rates
        # Exact ZOH b = (1-exp(-step*rate))/rate * B.
        b=-torch.expm1(log_a)/rates*self.input_map.to(dtype)
        return log_a,b,self.output_map.to(dtype)

    def forward(self,u):
        if u.ndim!=3 or u.shape[-1]!=self.width or u.shape[1]<1:
            raise ValueError('Expected (batch, positive_length, width)')
        # FFT float32 under AMP, float64 for double verification; no token loop.
        dtype=torch.float64 if u.dtype==torch.float64 else torch.float32
        with torch.autocast(device_type=u.device.type,enabled=False):
            x=u.to(dtype);length=x.shape[1]
            log_a,b,c=self.discrete_parameters(dtype)
            t=torch.arange(length,device=u.device,dtype=dtype)
            kernel=(torch.exp(log_a[:,:,None]*t)*(b*c)[:,:,None]).sum(1)
            fft_size=1 << (2*length-1).bit_length()
            spectrum=torch.fft.rfft(x.transpose(1,2).contiguous(),n=fft_size)
            weights=torch.fft.rfft(kernel,n=fft_size)
            y=torch.fft.irfft(spectrum*weights[None],n=fft_size)[...,:length]
            y=y.transpose(1,2)+x*self.direct.to(dtype)
        return y.to(u.dtype)


class SSMB(nn.Module):
    """Two inputs -> local1/3/5 residual -> shared four-way LTI-SSM residual."""
    def __init__(self,width):
        super().__init__()
        self.deep=projection(width,width);self.skip=projection(width,width)
        self.reduce=projection(2*width,width)
        self.local=Local135(width)
        self.norm=nn.LayerNorm(width)
        self.ssm=DiagonalLTISSM(width,state_size=16)
        self.context_out=nn.Conv2d(width,width,1)

    def forward(self,deep,skip):
        deep=F.interpolate(deep,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        x=self.reduce(torch.cat((self.deep(deep),self.skip(skip)),1))
        x=self.local(x);h,w=x.shape[-2:]
        context=self.ssm(self.norm(pack_directions(x)))
        return x+self.context_out(restore_directions(context,h,w))
