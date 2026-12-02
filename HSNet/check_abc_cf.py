"""Run from HSNet/: python check_abc_cf.py --device cuda --size 352."""
import argparse
import torch
from lib.pvt import HSNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['abc_cf', 'abc_cf_p2'], default='abc_cf')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--size', type=int, default=352)
    parser.add_argument('--channel', type=int, default=32)
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(2)
    full_b = args.device == 'cuda'
    if full_b and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; CPU mode explicitly disables module B.')
    torch.manual_seed(17)
    model = HSNet(channel=args.channel, pretrained=None,
                  fusion_variant=args.variant, use_b=full_b).to(args.device)
    model.train()
    x = torch.randn(1, 3, args.size, args.size, device=args.device)
    final, coarse = model(x)
    assert final.shape == coarse.shape == (1, 1, args.size, args.size)
    target = torch.rand_like(final)
    loss = (torch.nn.functional.binary_cross_entropy_with_logits(final, target)
            + 0.4 * torch.nn.functional.binary_cross_entropy_with_logits(coarse, target))
    loss.backward()
    bad = [name for name, p in model.named_parameters()
           if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    if bad:
        raise AssertionError('Missing/nonfinite gradients: ' + ', '.join(bad))
    if full_b:
        torch.cuda.synchronize()
    print('PASS:', args.device, 'official Mamba B enabled:', full_b,
          'outputs:', tuple(final.shape), tuple(coarse.shape),
          'parameters:', sum(p.numel() for p in model.parameters()))


if __name__ == '__main__':
    main()

