"""
Stage 1 of ConASD: train the ResNet encoder with supervised contrastive loss.

Example (scanpath images, 200 shots per class):
  python main_supcon.py --data_root datasets/scanpath --train_set fewshot/200shot \
         --epochs 100 --batch_size 16
"""
from __future__ import print_function

import argparse
import math
import os
import sys
import time

import torch
import torch.backends.cudnn as cudnn
from torchvision import transforms, datasets

import util
from util import TwoCropTransform, AverageMeter, adjust_learning_rate, warmup_learning_rate
from util import set_optimizer, save_model, get_device, load_norm, set_seed
from networks.resnet_big import SupConResNet
from losses import SupConLoss


def parse_option():
    parser = argparse.ArgumentParser('ConASD stage 1: SupCon encoder')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)

    # optimization (paper: Adam, lr 1e-3, weight decay 1e-4)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'])
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--lr_decay_epochs', type=str, default='700,800,900')
    parser.add_argument('--lr_decay_rate', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.1)

    # model / data
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--stem', default='cifar', choices=['cifar', 'imagenet'],
                        help='cifar = original ConASD; imagenet = less GPU memory at 224 px')
    parser.add_argument('--data_root', type=str, required=True,
                        help='e.g. datasets/scanpath (made by prepare_splits.py)')
    parser.add_argument('--train_set', type=str, default='train_full',
                        help='train_full or fewshot/<k>shot')
    parser.add_argument('--mean', nargs=3, type=float, default=None)
    parser.add_argument('--std', nargs=3, type=float, default=None)
    parser.add_argument('--size', type=int, default=224, help='input size (images are 224 x 224)')
    parser.add_argument('--method', type=str, default='SupCon', choices=['SupCon', 'SimCLR'])
    parser.add_argument('--temp', type=float, default=0.01, help='temperature')

    parser.add_argument('--cosine', action='store_true')
    parser.add_argument('--warm', action='store_true')
    parser.add_argument('--trial', type=str, default='0')
    parser.add_argument('--save_root', type=str, default='save')
    parser.add_argument('--n_views', type=int, default=2, help='augmented views per image (more helps with few images)')
    parser.add_argument('--pretrained', action='store_true', help='start the encoder from ImageNet weights')
    opt = parser.parse_args()

    opt.lr_decay_epochs = [int(it) for it in opt.lr_decay_epochs.split(',')]
    rep = os.path.basename(os.path.normpath(opt.data_root))
    shots = opt.train_set.replace('fewshot/', '').replace('/', '_')
    opt.model_name = '{}_{}_{}_{}_lr_{}_bsz_{}_temp_{}_trial_{}'.format(
        opt.method, rep, shots, opt.model, opt.learning_rate, opt.batch_size, opt.temp, opt.trial)
    if opt.n_views != 2:
        opt.model_name += '_views{}'.format(opt.n_views)
    if opt.pretrained:
        opt.model_name += '_pt'
    if opt.cosine:
        opt.model_name += '_cosine'
    if opt.batch_size > 256:
        opt.warm = True
    if opt.warm:
        opt.model_name += '_warm'
        opt.warmup_from = 0.01
        opt.warm_epochs = 10
        if opt.cosine:
            eta_min = opt.learning_rate * (opt.lr_decay_rate ** 3)
            opt.warmup_to = eta_min + (opt.learning_rate - eta_min) * (
                1 + math.cos(math.pi * opt.warm_epochs / opt.epochs)) / 2
        else:
            opt.warmup_to = opt.learning_rate
    opt.save_folder = os.path.join(opt.save_root, 'SupCon', opt.model_name)
    os.makedirs(opt.save_folder, exist_ok=True)
    return opt


def set_loader(opt):
    mean, std = load_norm(opt.data_root, opt.mean, opt.std)
    train_transform = util.train_transform(opt.data_root, opt.size, mean, std, jitter=True)
    train_dataset = util.EyeImageFolder(root=os.path.join(opt.data_root, opt.train_set),
                                         transform=TwoCropTransform(train_transform, opt.n_views))
    print('classes:', train_dataset.class_to_idx, '| training images:', len(train_dataset))
    return torch.utils.data.DataLoader(
        train_dataset, batch_size=opt.batch_size, shuffle=True, drop_last=len(train_dataset) > opt.batch_size,
        num_workers=opt.num_workers, pin_memory=torch.cuda.is_available())


def set_model(opt):
    model = SupConResNet(name=opt.model, stem=opt.stem, pretrained=opt.pretrained)
    criterion = SupConLoss(temperature=opt.temp)
    device = get_device()
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model.encoder = torch.nn.DataParallel(model.encoder)
    model, criterion = model.to(device), criterion.to(device)
    cudnn.benchmark = torch.cuda.is_available()
    return model, criterion, device


def train(train_loader, model, criterion, optimizer, epoch, opt, device):
    model.train()
    batch_time, losses = AverageMeter(), AverageMeter()
    end = time.time()
    for idx, (images, labels) in enumerate(train_loader):
        n = len(images)
        images = torch.cat(images, dim=0).to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bsz = labels.shape[0]
        warmup_learning_rate(opt, epoch, idx, len(train_loader), optimizer)

        features = model(images)
        features = torch.stack(torch.split(features, [bsz] * n, dim=0), dim=1)   # [bsz, n_views, dim]
        loss = criterion(features, labels) if opt.method == 'SupCon' else criterion(features)

        losses.update(loss.item(), bsz)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_time.update(time.time() - end)
        end = time.time()
        if (idx + 1) % opt.print_freq == 0:
            print('Train: [{0}][{1}/{2}]\tBT {bt.val:.3f}\tloss {loss.val:.3f} ({loss.avg:.3f})'.format(
                epoch, idx + 1, len(train_loader), bt=batch_time, loss=losses))
            sys.stdout.flush()
    return losses.avg


def main():
    opt = parse_option()
    set_seed(opt.seed)
    train_loader = set_loader(opt)
    model, criterion, device = set_model(opt)
    optimizer = set_optimizer(opt, model)
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)
        t1 = time.time()
        loss = train(train_loader, model, criterion, optimizer, epoch, opt, device)
        print('epoch {}, loss {:.4f}, time {:.1f}s'.format(epoch, loss, time.time() - t1))
        if epoch % opt.save_freq == 0:
            save_model(model, optimizer, opt, epoch,
                       os.path.join(opt.save_folder, 'ckpt_epoch_{}.pth'.format(epoch)))
    save_file = os.path.join(opt.save_folder, 'last.pth')
    save_model(model, optimizer, opt, opt.epochs, save_file)
    print('encoder saved to', save_file)


if __name__ == '__main__':
    main()
