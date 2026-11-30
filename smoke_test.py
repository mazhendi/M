"""Exercise all ablations against the real upstream encoder on CPU."""

import itertools

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from hsnet_pd import HSNetPD


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    image = torch.randn(2, 3, 65, 97)
    target = (torch.rand(2, 1, 65, 97) > 0.5).float()
    for adaptive, detail in itertools.product((False, True), repeat=2):
        model = HSNetPD(adaptive_fusion=adaptive, detail_refinement=detail)
        outputs = model(image)
        assert len(outputs) == 4
        assert all(output.shape == target.shape and torch.isfinite(output).all() for output in outputs)
        loss = sum(binary_cross_entropy_with_logits(output, target) for output in outputs)
        loss.backward()
        assert model.backbone.patch_embed1.proj.weight.grad.abs().sum() > 0
        if adaptive:
            assert all(fusion.gate.weight.grad.abs().sum() > 0 for fusion in model.fusions)
        if detail:
            assert model.detail.correction[-1].weight.grad.abs().sum() > 0
        print(f"adaptive_fusion={adaptive}, detail_refinement={detail}, "
              f"parameters={sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
