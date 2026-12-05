import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
from lib.pvt import HSNet
from utils.dataloader import test_dataset
import cv2

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sam2_checkpoint', default=None, help='Official SAM2.1 Hiera-B+ pretrained checkpoint (required for dual_sam training)')
    parser.add_argument('--dual_dim', type=int, default=128, help='dual_sam decoder width')
    parser.add_argument('--channel', type=int, default=32)
    parser.add_argument('--disable_c', action='store_true', help='hsnet_abc/hsnet_wmc: replace C with mean auxiliary logits')
    parser.add_argument('--keep_csa', action='store_true', help='hsnet_replace: retain original CSA')
    parser.add_argument('--keep_hsc', action='store_true', help='hsnet_replace: retain original HSC')
    parser.add_argument('--with_msp', action='store_true', help='Explicit MSP ablation; default is no MSP')
    parser.add_argument('--prediction_mode', choices=['auto', 'final', 'sum'], default='auto',
                        help='Use fixed final/sum inference across ablations; auto follows each model')
    parser.add_argument('--fusion_variant', choices=['v3', 'r2', 'msmlp', 'abc_cf', 'abc_cf_p2', 'simple_c', 'abc_progressive', 'hsnet_replace', 'hsnet_reference', 'hsnet_abc', 'hsnet_wmc', 'hsnet_wmc_parallel', 'dual_sam'], default='v3')
    parser.add_argument('--output_head', choices=['auto', 'final', 'coarse', 'both'], default='auto',
                        help='Two-head models: export final/coarse independently; auto preserves default inference')
    parser.add_argument('--testsize', type=int, default=352, help='testing size')
    parser.add_argument('--pth_path', type=str, default='./model_pth/HSNet.pth')
    parser.add_argument('--result_path', default='./result_map/PolypPVT/')
    opt = parser.parse_args()
    if opt.fusion_variant == 'dual_sam' and opt.prediction_mode == 'sum':
        parser.error('dual_sam uses final logits; --prediction_mode sum is not supported')
    model = HSNet(channel=opt.channel, fusion_variant=opt.fusion_variant, pretrained=None,
                  replace_csa=not opt.keep_csa, replace_hsc=not opt.keep_hsc, msp=opt.with_msp, prediction_refinement=not opt.disable_c, sam2_checkpoint=opt.sam2_checkpoint, dual_dim=opt.dual_dim)
    model.load_state_dict(torch.load(opt.pth_path))
    model.cuda()
    model.eval()
    is_two_head = model.coarse_fine
    if opt.output_head != 'auto' and not is_two_head:
        parser.error('--output_head final/coarse/both requires a two-head model')

    for _data_name in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:

        ##### put data_path here #####
        data_path = './dataset/TestDataset/{}'.format(_data_name)
        ##### save_path #####
        save_path = os.path.join(opt.result_path, _data_name) + '/'

        if not os.path.exists(save_path):
            os.makedirs(save_path)
        image_root = '{}/images/'.format(data_path)
        gt_root = '{}/masks/'.format(data_path)
        num1 = len(os.listdir(gt_root))
        test_loader = test_dataset(image_root, gt_root, opt.testsize)
        for i in range(num1):
            image, gt, name = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda()
            with torch.no_grad():
                outputs = model(image)
            if opt.output_head == 'both':
                selected = {'final': outputs[0], 'coarse': outputs[1]}
            elif opt.output_head == 'coarse':
                selected = {'coarse': outputs[1]}
            else:
                if opt.prediction_mode == 'final':
                    logits = outputs[0]
                elif opt.prediction_mode == 'sum':
                    logits = sum(outputs[1:]) if len(outputs) == 5 else sum(outputs)
                else:
                    logits = outputs[0] if is_two_head or model.final_only else sum(outputs)
                selected = {'final': logits}
            for head_name, logits in selected.items():
                res = F.interpolate(logits, size=gt.shape, mode='bilinear', align_corners=False)
                res = res.sigmoid().cpu().numpy().squeeze()
                # Preserve the existing evaluation normalization for comparability.
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                destination = (os.path.join(opt.result_path, head_name, _data_name)
                               if opt.output_head == 'both' else save_path)
                os.makedirs(destination, exist_ok=True)
                cv2.imwrite(os.path.join(destination, name), res * 255)
        print(_data_name, 'Finish!')
