"""Numerical parity with HSFNet author Train.py (qyl-123/HSFNet).
Only deprecated reduce= spelling is modernized to reduction=.
"""
import torch
import torch.nn.functional as F
from Train_image_abc import structure_loss

def author_structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    for shape in ((2,1,17,19),(1,1,64,64)):
        for kind in ("empty","full","binary","soft"):
            mask=torch.rand(shape,dtype=torch.float64)
            if kind=="empty": mask.zero_()
            elif kind=="full": mask.fill_(1)
            elif kind=="binary": mask=mask.round()
            for scale in (1,100):
                x=(torch.randn(shape,dtype=torch.float64)*scale).requires_grad_()
                y=x.detach().clone().requires_grad_()
                actual=structure_loss(x,mask)
                expected=author_structure_loss(y,mask)
                torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
                actual.backward();expected.backward()
                assert torch.isfinite(actual) and torch.isfinite(x.grad).all()
                torch.testing.assert_close(x.grad,y.grad,rtol=1e-12,atol=1e-12)
    outputs=[torch.randn(2,1,32,32,requires_grad=True) for _ in range(4)]
    mask=torch.rand_like(outputs[0]).round()
    actual=sum(structure_loss(x,mask) for x in outputs)
    expected=sum(author_structure_loss(x,mask) for x in outputs)
    torch.testing.assert_close(actual,expected)
    actual.backward()
    assert all(x.grad is not None and x.grad.abs().sum()>0 for x in outputs)
    print("PASS author parity: 16 value/gradient cases, extreme logits, legacy weighted four-loss formula")

if __name__=="__main__": main()

