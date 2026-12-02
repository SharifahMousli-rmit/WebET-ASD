"""
Stage 2 of ConASD: train a linear classifier on the SupCon encoder.
The paper fine-tunes the encoder together with the classifier (--finetune);
without it, the encoder is frozen (linear evaluation, as in main_linear_old.py).
The model with the best validation score (AUC by default, --select) is evaluated on the test set.

Stabilising options for small training sets (all on by default):
  --encoder_lr_scale 0.1   encoder learning rate = 0.1 x classifier learning rate when fine-tuning
  BatchNorm frozen         running statistics of the SupCon encoder are kept (--train_bn to update them)
  class weights            inverse-frequency weights in the loss (--no_class_weights to switch off)

Example:
  python main_linear.py --data_root datasets/scanpath --train_set fewshot/200shot \
         --ckpt save/SupCon/<model_name>/last.pth --finetune --epochs 100
"""
from __future__ import print_function

import argparse
import copy
import os
import sys
import time

import torch
import torch.backends.cudnn as cudnn
from torchvision import transforms, datasets

import util
from util import AverageMeter, adjust_learning_rate, warmup_learning_rate, accuracy
from util import set_optimizer, get_device, load_norm, eval_transform, set_seed
from networks.resnet_big import SupConResNet, LinearClassifier
from evaluate import predict, report, plot_curves


def parse_option():
    parser = argparse.ArgumentParser('ConASD stage 2: classifier')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'])
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--lr_decay_epochs', type=str, default='60,75,90')
    parser.add_argument('--lr_decay_rate', type=float, default=0.2)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.1)
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--stem', default='cifar', choices=['cifar', 'imagenet'],
                        help='cifar = original ConASD; imagenet = less GPU memory at 224 px')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--train_set', type=str, default='train_full')
    parser.add_argument('--mean', nargs=3, type=float, default=None)
    parser.add_argument('--std', nargs=3, type=float, default=None)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--cosine', action='store_true')
    parser.add_argument('--warm', action='store_true')
    parser.add_argument('--finetune', action='store_true', help='also update the encoder (as in the paper)')
    parser.add_argument('--ckpt', type=str, required=True, help='SupCon checkpoint from main_supcon.py')
    parser.add_argument('--results_root', type=str, default='results')
    parser.add_argument('--encoder_lr_scale', type=float, default=0.1,
                        help='encoder learning rate as a fraction of the classifier learning rate')
    parser.add_argument('--train_bn', action='store_true', help='update BatchNorm statistics (not recommended)')
    parser.add_argument('--no_class_weights', action='store_true')
    parser.add_argument('--select', default='auc', choices=['auc', 'bal_acc', 'acc'],
                        help='validation metric used to pick the best epoch')
    opt = parser.parse_args()
    opt.lr_decay_epochs = [int(it) for it in opt.lr_decay_epochs.split(',')]
    if opt.warm:
        opt.warmup_from, opt.warm_epochs, opt.warmup_to = 0.01, 10, opt.learning_rate
    rep = os.path.basename(os.path.normpath(opt.data_root))
    shots = opt.train_set.replace('fewshot/', '').replace('/', '_')
    opt.out_dir = os.path.join(opt.results_root, 'ConASD', rep, shots)
    os.makedirs(opt.out_dir, exist_ok=True)
    return opt


def set_loader(opt):
    mean, std = load_norm(opt.data_root, opt.mean, opt.std)
    train_transform = util.train_transform(opt.data_root, opt.size, mean, std, jitter=False)
    tf = eval_transform(opt.size, mean, std, opt.data_root)
    tr = util.EyeImageFolder(os.path.join(opt.data_root, opt.train_set), transform=train_transform)
    va = util.EyeImageFolder(os.path.join(opt.data_root, 'val'), transform=tf)
    te = util.EyeImageFolder(os.path.join(opt.data_root, 'test'), transform=tf)
    kw = dict(num_workers=opt.num_workers, pin_memory=torch.cuda.is_available())
    print('classes:', tr.class_to_idx, '| train/val/test images:', len(tr), len(va), len(te))
    return (torch.utils.data.DataLoader(tr, batch_size=opt.batch_size, shuffle=True, **kw),
            torch.utils.data.DataLoader(va, batch_size=32, shuffle=False, **kw),
            torch.utils.data.DataLoader(te, batch_size=32, shuffle=False, **kw), tr.class_to_idx, tr)


def set_model(opt):
    device = get_device()
    model = SupConResNet(name=opt.model, stem=opt.stem)
    classifier = LinearClassifier(name=opt.model, num_classes=2)
    state = torch.load(opt.ckpt, map_location='cpu', weights_only=False)['model']
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model, classifier = model.to(device), classifier.to(device)
    cudnn.benchmark = torch.cuda.is_available()
    return model, classifier, torch.nn.CrossEntropyLoss().to(device), device


def run_epoch(loader, model, classifier, criterion, opt, device, optimizer=None, epoch=0):
    train = optimizer is not None
    model.train(train and opt.finetune)
    if train and opt.finetune and not opt.train_bn:
        util.freeze_bn(model)
    classifier.train(train)
    losses, top1 = AverageMeter(), AverageMeter()
    for idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        if train:
            warmup_learning_rate(opt, epoch, idx, len(loader), optimizer)
        with torch.set_grad_enabled(train and opt.finetune):
            feats = model.encoder(images)
        with torch.set_grad_enabled(train):
            output = classifier(feats)
            loss = criterion(output, labels)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        losses.update(loss.item(), images.size(0))
        top1.update(accuracy(output, labels)[0].item(), images.size(0))
    return losses.avg, top1.avg


def main():
    opt = parse_option()
    set_seed(opt.seed)
    train_loader, val_loader, test_loader, class_to_idx, train_set = set_loader(opt)
    model, classifier, criterion, device = set_model(opt)
    if not opt.no_class_weights:
        criterion = torch.nn.CrossEntropyLoss(weight=util.class_weights(train_set, device))
    groups = [{'params': classifier.parameters(), 'lr_scale': 1.0}]
    if opt.finetune:
        groups.append({'params': model.encoder.parameters(), 'lr_scale': opt.encoder_lr_scale})
    optimizer = set_optimizer(opt, groups)
    fwd = lambda x: (lambda f: (classifier(f), f))(model.encoder(x))

    hist, best = [], (-1, None)
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)
        t1 = time.time()
        tl, ta = run_epoch(train_loader, model, classifier, criterion, opt, device, optimizer, epoch)
        vl, va = run_epoch(val_loader, model, classifier, criterion, opt, device)
        model.eval(); classifier.eval()
        vdf, _ = predict(val_loader, fwd, device)
        vs = util.val_score(vdf, opt.select)
        hist.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print('epoch {} ({:.0f}s): train acc {:.2f} loss {:.3f} | val acc {:.2f} loss {:.3f} {} {:.3f}'.format(
            epoch, time.time() - t1, ta, tl, va, vl, opt.select, vs))
        sys.stdout.flush()
        if vs > best[0]:
            best = (vs, epoch, copy.deepcopy(model.state_dict()), copy.deepcopy(classifier.state_dict()))
    plot_curves(hist, opt.out_dir)

    print('best validation {} {:.3f} at epoch {}'.format(opt.select, best[0], best[1]))
    model.load_state_dict(best[2]); classifier.load_state_dict(best[3])
    model.eval(); classifier.eval()
    df, emb = predict(test_loader, fwd, device)
    vdf, _ = predict(val_loader, fwd, device)
    report(df, emb, class_to_idx, opt.out_dir, 'ConASD ' + opt.out_dir.split(os.sep, 2)[-1], val_df=vdf)


if __name__ == '__main__':
    main()
