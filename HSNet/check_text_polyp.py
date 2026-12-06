"""Offline correctness checks; uses random PVT/CLIP configs, NOT pretrained accuracy."""
import tempfile
from pathlib import Path
import torch
from lib.text_polyp import VisualTextRefinement, WordRegionAssociation, MultiScaleReconstruction, TextPolypNet
from Train_text import structure_loss
from utils.text_polyp_data import TextPolypDataset, read_texts


def main():
    torch.set_num_threads(2); torch.manual_seed(7)
    a = VisualTextRefinement(16, 32, 16, 4)
    t = torch.randn(2, 6, 16, requires_grad=True)
    v = torch.randn(2, 32, 3, 3, requires_grad=True)
    valid = torch.tensor([[1,1,1,0,0,0], [0,0,0,0,0,0]], dtype=torch.bool)
    refined = a(t, v, valid)
    assert torch.count_nonzero(refined[~valid]) == 0
    refined.square().mean().backward()
    assert v.grad.abs().sum() > 0 and t.grad.abs().sum() > 0
    b = WordRegionAssociation(16, 4)
    x = torch.randn(2,16,5,7,requires_grad=True)
    words = torch.randn(2,6,16,requires_grad=True)
    out = b(x, words, valid, torch.tensor([True, False]))
    assert torch.equal(out[1], x[1]) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert words.grad[0].abs().sum() > 0 and words.grad[1].abs().sum() == 0
    assert torch.equal(b(x, words, valid * False, torch.zeros(2, dtype=torch.bool)), x)
    # Masked token values cannot affect active image predictions.
    changed = words.detach().clone(); changed[~valid] = 1e6
    assert torch.allclose(out.detach(), b(x.detach(), changed, valid, torch.tensor([True,False])), atol=1e-6)
    c = MultiScaleReconstruction(16, 24, 16)
    deep = torch.randn(2,16,4,5,requires_grad=True)
    skip = torch.randn(2,24,7,9,requires_grad=True)
    fused = c(deep, skip); assert fused.shape == (2,16,7,9)
    fused.square().mean().backward()
    assert deep.grad.abs().sum() > 0 and skip.grad.abs().sum() > 0
    for branch in c.branches:
        assert branch.weight.grad.abs().sum() > 0
    print('PASS A/B/C gradients, mask isolation, exact invalid-text identity, odd-size fusion')
    model = TextPolypNet(text_dim=16, width=32, text_dropout=0).eval()
    image = torch.randn(2,3,64,64)
    with torch.no_grad():
        visual = model(image)
        empty = model(image, torch.full((2,6,16), float('nan')), valid, torch.zeros(2,dtype=torch.bool))
    assert all(torch.equal(y,z) for y,z in zip(visual, empty))
    # Hook proves aux is computed from output AFTER B2, not before it.
    captured = {}
    h = model.b2.register_forward_hook(lambda module, inputs, output: captured.update(b2=output))
    h2 = model.aux_head.register_forward_pre_hook(lambda module, inputs: captured.update(aux=inputs[0]))
    model.train()
    main_logits, aux = model(image, torch.randn(2,6,16), valid, valid.any(1))
    assert captured['b2'] is captured['aux']
    mask = torch.rand_like(main_logits).round()
    loss = structure_loss(main_logits, mask) + .4 * structure_loss(aux, mask)
    loss.backward(); assert torch.isfinite(loss)
    for name, module in [('A',model.a),('B3',model.b3),('B2',model.b2),('C1',model.c1),('C2',model.c2),('C3',model.c3)]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()), name
    assert model.backbone.patch_embed1.proj.weight.grad.abs().sum() > 0
    h.remove(); h2.remove()
    model.eval()
    with torch.no_grad():
        for size in (352,448):
            outputs = model(torch.randn(1,3,size,size), torch.randn(1,6,16), valid[:1], torch.ones(1,dtype=torch.bool))
            assert all(y.shape == (1,1,size,size) and torch.isfinite(y).all() for y in outputs)
    print('PASS actual PVT forward 352/448, full backward, aux-after-B2, NaN-disabled-text exact bypass')
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); (root/'images').mkdir(); (root/'masks').mkdir()
        Image.new('RGB',(10,8)).save(root/'images'/'a.jpg')
        Image.new('L',(10,8),255).save(root/'masks'/'a.png')
        cache = {'max_length':6,'text_dim':16,'records':{('val','ValDataset','a.jpg'):{'tokens':torch.randn(6,16),'token_valid':valid[0]}}}
        ds = TextPolypDataset(root,'val','ValDataset',cache,32)
        assert ds[0]['mask'].shape == (1,32,32)
        try:
            TextPolypDataset(root,'test','Other',cache,32)
        except ValueError:
            pass
        else:
            raise AssertionError('Missing key must fail')
        csv = root/'texts.csv'; csv.write_text('split,dataset,filename,text\nval,ValDataset,a.jpg,hello\nval,ValDataset,a.jpg,duplicate\n')
        try:
            read_texts(csv)
        except ValueError:
            pass
        else:
            raise AssertionError('Duplicate key must fail')
    print('PASS strict CSV keys, mixed image/mask extensions, missing-key and duplicate rejection')
    print('ALL CHECKS PASSED (random initialization; no performance claim)')


if __name__ == '__main__':
    main()
