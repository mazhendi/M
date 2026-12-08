"""Check ordinary BCE/IoU arithmetic, empty masks and four-head gradients."""
import math
import torch
from Train_image_abc import bce_iou_loss, supervised_loss


def main():
    torch.set_num_threads(2)
    # Zero logits: p=.5; one positive among four pixels.
    x=torch.zeros(1,1,2,2,dtype=torch.float64,requires_grad=True)
    y=torch.tensor([[[[1.,0.],[0.,0.]]]],dtype=torch.float64)
    expected=math.log(2)+1-1.5/3.5
    torch.testing.assert_close(bce_iou_loss(x,y),torch.tensor(expected,dtype=x.dtype))
    for target in (0.,1.):
        for value in (-100.,0.,100.):
            logits=torch.full((2,1,7,9),value,requires_grad=True)
            mask=torch.full_like(logits,target)
            loss=bce_iou_loss(logits,mask)
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    outputs=[x.detach().clone().requires_grad_() for _ in range(4)]
    loss=supervised_loss(outputs,y)
    torch.testing.assert_close(loss,4*bce_iou_loss(x,y))
    loss.backward()
    for output in outputs:
        assert output.grad is not None and output.grad.abs().sum()>0
    print('PASS unweighted hand calculation, empty/full masks, extreme logits, four unit gradients')


if __name__=='__main__':main()
