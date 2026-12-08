"""Six-metric HSNet-style protocol, with exact histogram threshold curves.

meanDic/meanIoU/meanEm average 256 thresholds, NOT fixed0.5 Dice or maxEm.
Sm/wFm implementations are vendored separately with attribution in NOTICE.md.
"""
import numpy as np
from .vendor.eval_functions import StructureMeasure,original_WFb

NAMES=['meanDic','meanIoU','wFm','Sm','meanEm','mae']


def threshold_curves(pred_u8,gt):
    """Match >= comparisons on normalized uint8 PNG values and float64 thresholds."""
    gt=gt.astype(bool);n=gt.size;positives=int(gt.sum())
    fg=np.bincount(pred_u8[gt],minlength=256).astype(np.float64)
    bg=np.bincount(pred_u8[~gt],minlength=256).astype(np.float64)
    selected=(np.arange(256,dtype=np.float64)/255)[None,:]>=np.linspace(1,0,256)[:,None]
    tp=selected@fg;fp=selected@bg;fn=positives-tp;tn=n-positives-fp
    dice=np.divide(2*tp,positives+tp+fp,out=np.zeros(256),where=tp>0)
    iou=np.divide(tp,positives+fp,out=np.zeros(256),where=tp>0)
    eps=np.finfo(np.float64).eps
    if positives==0:em=(tn+fn)/(n-1+eps)
    elif positives==n:em=(tp+fp)/(n-1+eps)
    else:
        mp=(tp+fp)/n;mg=positives/n
        em=np.zeros(256)
        for pv,gv,count in ((1,1,tp),(1,0,fp),(0,1,fn),(0,0,tn)):
            ap=pv-mp;ag=gv-mg
            alignment=2*ap*ag/(ap*ap+ag*ag+eps)
            em+=count*(alignment+1)**2/4
        em/=n-1+eps
    return dice,iou,em


def six_metrics(pred_u8,gt):
    if pred_u8.dtype!=np.uint8 or pred_u8.ndim!=2 or gt.shape!=pred_u8.shape:
        raise ValueError('Expected same-size grayscale uint8 prediction and binary GT')
    pred=pred_u8.astype(np.float64)/255;gt=gt.astype(np.float64)
    dice,iou,em=threshold_curves(pred_u8,gt)
    sm=StructureMeasure(pred,gt)
    # No foreground: define weighted F as0 rather than legacy empty-mean NaN.
    wfm=original_WFb(pred,gt) if gt.sum() else 0.
    result=dict(zip(NAMES,[dice.mean(),iou.mean(),wfm,sm,em.mean(),np.abs(pred-gt).mean()]))
    if not all(np.isfinite(x) for x in result.values()):raise ValueError('Nonfinite metric; inspect mask geometry')
    return {k:float(v) for k,v in result.items()}
