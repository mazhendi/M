import torch
from torch.autograd import Variable
import os
import argparse
from datetime import datetime
from lib.pvt import HSNet
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter
import torch.nn.functional as F
import numpy as np
import logging

import matplotlib.pyplot as plt

def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


@torch.no_grad()
def test(model, path, dataset=None):

    data_path = os.path.join(path, dataset) if dataset is not None else path
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, 352)
    DSC = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        outputs = model(image)
        if opt.prediction_mode == 'final':
            logits = outputs[0]
        elif opt.prediction_mode == 'sum':
            logits = sum(outputs[1:]) if len(outputs) == 5 else sum(outputs)
        else:
            logits = outputs[0] if len(outputs) == 2 or model.final_only else sum(outputs)
        # eval Dice
        res = F.upsample(logits, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        input = res
        target = np.array(gt)
        N = gt.shape
        smooth = 1
        input_flat = np.reshape(input, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
        dice = '{:.4f}'.format(dice)
        dice = float(dice)
        DSC = DSC + dice

    return DSC / num1



def train(train_loader, model, optimizer, epoch, test_path):
    model.train()
    global best
    size_rates = [0.75, 1, 1.25]
    loss_P2_record = AvgMeter()
    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            # ---- rescale ----
            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            # ---- forward ----
            outputs = model(images)
            losses = [structure_loss(pred, gts) for pred in outputs]
            # abc_cf returns (final, coarse); legacy variants keep four equal losses.
            if len(outputs) == 5:
                loss = losses[0] + opt.fusion_aux_weight * sum(losses[1:])
            else:
                loss = losses[0] + opt.aux_weight * losses[1] if len(outputs) == 2 else sum(losses)
            # ---- backward ----
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            # ---- recording loss ----
            if rate == 1:
                loss_P2_record.update(loss.detach(), images.shape[0])
        # ---- train visualization ----
        if i % 20 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' lateral-5: {:0.4f}] lr'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_P2_record.show()), optimizer.param_groups[0]['lr'])
    # save model
    save_path = (opt.train_save)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), save_path +str(epoch)+ 'PolypPVT.pth')
    # choose the best model

    global dict_plot

    if opt.val_path:
        # An explicitly supplied independent validation directory selects ONE
        # checkpoint. Never inspect the five final test sets on this route.
        meandice = test(model, opt.val_path)
        logging.info('epoch: %s, validation Dice: %s', epoch, meandice)
        print('Validation Dice:', meandice)
    else:
        # Historical route retained only for reproducing older experiments.
        test1path = './dataset/TestDataset/'
        for dataset in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
            dataset_dice = test(model, test1path, dataset)
            logging.info('epoch: {}, dataset: {}, dice: {}'.format(epoch, dataset, dataset_dice))
            print(dataset, ': ', dataset_dice)
            dict_plot[dataset].append(dataset_dice)
        meandice = test(model, test_path, 'test')
    dict_plot['test'].append(meandice)
    if meandice > best:
        best = meandice
        torch.save(model.state_dict(), save_path + 'PolypPVT.pth')
        torch.save(model.state_dict(), save_path +str(epoch)+ 'PolypPVT-best.pth')
        print('best selection Dice:', best)
        logging.info('best selection Dice: %s', best)


def plot_train(dict_plot=None, name = None):
    color = ['red', 'lawngreen', 'lime', 'gold', 'm', 'plum', 'blue']
    line = ['-', "--"]
    for i in range(len(name)):
        plt.plot(dict_plot[name[i]], label=name[i], color=color[i], linestyle=line[(i + 1) % 2])
        transfuse = {'CVC-300': 0.902, 'CVC-ClinicDB': 0.918, 'Kvasir': 0.918, 'CVC-ColonDB': 0.773,'ETIS-LaribPolypDB': 0.733, 'test':0.83}
        plt.axhline(y=transfuse[name[i]], color=color[i], linestyle='-')
    plt.xlabel("epoch")
    plt.ylabel("dice")
    plt.title('Train')
    plt.legend()
    plt.savefig('eval.png')
    # plt.show()


if __name__ == '__main__':
    dict_plot = {'CVC-300':[], 'CVC-ClinicDB':[], 'Kvasir':[], 'CVC-ColonDB':[], 'ETIS-LaribPolypDB':[], 'test':[]}
    name = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'test']
    ##################model_name#############################
    model_name = 'PolypPVT'
    ###############################################
    parser = argparse.ArgumentParser()
    parser.add_argument('--fusion_aux_weight', type=float, default=0.25, help='hsnet_abc four auxiliary head loss weight')
    parser.add_argument('--aux_weight', type=float, default=0.4, help='abc_cf coarse auxiliary loss weight; experimental default')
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

    parser.add_argument('--epoch', type=int,
                        default=100, help='epoch number')

    parser.add_argument('--lr', type=float,
                        default=5*1e-5, help='learning rate')

    parser.add_argument('--optimizer', type=str,
                        default='AdamW', help='choosing optimizer AdamW or SGD')

    parser.add_argument('--augmentation',
                        default=True, help='choose to do random flip rotation')

    parser.add_argument('--batchsize', type=int,
                        default=8, help='training batch size')

    parser.add_argument('--trainsize', type=int,
                        default=352, help='training dataset size')

    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')

    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')

    parser.add_argument('--decay_epoch', type=int,
                        default=50, help='every n epochs decay learning rate')

    parser.add_argument('--train_path', type=str,
                        default='./dataset/TrainDataset/',
                        help='path to train dataset')

    parser.add_argument('--test_path', type=str,
                        default='./dataset/TestDataset/',
                        help='path to testing Kvasir dataset')

    parser.add_argument('--train_save', type=str,
                        default='./model_pth/'+model_name+'/')

    parser.add_argument('--val_path', default=None, help='Independent validation directory containing images/ and masks/')
    parser.add_argument('--seed', type=int, default=None, help='Fix Python/NumPy/PyTorch RNG seeds')
    opt = parser.parse_args()
    if opt.fusion_variant in {'hsnet_wmc', 'hsnet_wmc_parallel', 'dual_sam'} and not opt.val_path:
        parser.error('This variant requires --val_path; final test sets must not select checkpoints')
    if opt.fusion_variant == 'dual_sam':
        if not opt.sam2_checkpoint or not os.path.isfile(opt.sam2_checkpoint):
            parser.error('dual_sam requires an existing --sam2_checkpoint for pretrained initialization')
        if opt.prediction_mode == 'sum':
            parser.error('dual_sam uses final logits; --prediction_mode sum is not supported')
    if opt.val_path:
        for leaf in ('images', 'masks'):
            if not os.path.isdir(os.path.join(opt.val_path, leaf)):
                parser.error('--val_path must contain images/ and masks/')
        if os.path.realpath(opt.val_path) == os.path.realpath(opt.train_path):
            parser.error('Training and validation paths must differ')
    if opt.seed is not None:
        import random
        random.seed(opt.seed)
        np.random.seed(opt.seed)
        torch.manual_seed(opt.seed)
        torch.cuda.manual_seed_all(opt.seed)

    logging.basicConfig(filename='train_log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    # ---- build models ----
    # torch.cuda.set_device(0)  # set your gpu device
    model = HSNet(channel=opt.channel, fusion_variant=opt.fusion_variant,
                  replace_csa=not opt.keep_csa, replace_hsc=not opt.keep_hsc, msp=opt.with_msp, prediction_refinement=not opt.disable_c, sam2_checkpoint=opt.sam2_checkpoint, dual_dim=opt.dual_dim).cuda()

    best = 0

    params = (p for p in model.parameters() if p.requires_grad)

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

    print(optimizer)

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize,
                              augmentation=opt.augmentation)
    total_step = len(train_loader)

    print("#" * 20, "Start Training", "#" * 20)

    #for epoch in range(1, opt.epoch):
    #     adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
    #     train(train_loader, model, optimizer, epoch, opt.test_path)
    for epoch in range(1, opt.epoch):
        if epoch in [15, 30]:
            adjust_lr(optimizer, 0.5)
        train(train_loader, model, optimizer, epoch, opt.test_path)
    # plot the eval.png in the training stage
    # plot_train(dict_plot, name)
