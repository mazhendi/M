import random
import numpy as np
import torch
from torch.nn import functional as F


def structure_loss(logits,mask):
    weight=1+5*(F.avg_pool2d(mask,31,1,15)-mask).abs()
    bce=(weight*F.binary_cross_entropy_with_logits(logits,mask,reduction='none')).sum((2,3))/weight.sum((2,3))
    pred=logits.sigmoid();inter=(pred*mask*weight).sum((2,3));union=((pred+mask)*weight).sum((2,3))-inter
    return (bce+1-(inter+1)/(union+1)).mean()


def loss_fn(outputs,mask,aux_weight=.4):
    return structure_loss(outputs[0],mask)+aux_weight*structure_loss(outputs[1],mask)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])


def probability(logits,size,minmax=True):
    p=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).sigmoid()
    if minmax:
        lo=p.amin((-2,-1),keepdim=True);hi=p.amax((-2,-1),keepdim=True)
        p=(p-lo)/(hi-lo+1e-8)
    return p
