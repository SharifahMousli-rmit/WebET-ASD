from __future__ import print_function

import json
import math
import os

import numpy as np
import torch
import torch.optim as optim
from torchvision import transforms, datasets


class TwoCropTransform:
    """Create n augmented views of the same image (n = 2 in the original SupCon)"""
    def __init__(self, transform, n_views=2):
        self.transform = transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.transform(x) for _ in range(self.n_views)]


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def adjust_learning_rate(args, optimizer, epoch):
    lr = args.learning_rate
    if args.cosine:
        eta_min = lr * (args.lr_decay_rate ** 3)
        lr = eta_min + (lr - eta_min) * (
                1 + math.cos(math.pi * epoch / args.epochs)) / 2
    else:
        steps = np.sum(epoch > np.asarray(args.lr_decay_epochs))
        if steps > 0:
            lr = lr * (args.lr_decay_rate ** steps)

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_group.get('lr_scale', 1.0)


def warmup_learning_rate(args, epoch, batch_id, total_batches, optimizer):
    if args.warm and epoch <= args.warm_epochs:
        p = (batch_id + (epoch - 1) * total_batches) / \
            (args.warm_epochs * total_batches)
        lr = args.warmup_from + p * (args.warmup_to - args.warmup_from)

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr * param_group.get('lr_scale', 1.0)


def set_optimizer(opt, model):
    """Adam (as reported in the ConASD paper) or SGD (original code)."""
    params = model.parameters() if hasattr(model, 'parameters') else model
    if getattr(opt, 'optimizer', 'adam') == 'adam':
        return optim.Adam(params, lr=opt.learning_rate, weight_decay=opt.weight_decay)
    return optim.SGD(params, lr=opt.learning_rate, momentum=opt.momentum,
                     weight_decay=opt.weight_decay)


def save_model(model, optimizer, opt, epoch, save_file):
    print('==> Saving...')
    state = {
        'opt': vars(opt) if hasattr(opt, '__dict__') else opt,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
    }
    torch.save(state, save_file)
    del state


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_norm(split_root, mean=None, std=None):
    """mean/std: from command line if given, else from <split_root>/norm.json
    (computed on the training images by prepare_splits.py)."""
    if mean is not None and std is not None:
        return list(mean), list(std)
    with open(os.path.join(split_root, 'norm.json')) as f:
        d = json.load(f)
    return d['mean'], d['std']


def is_fusion(data_root):
    return 'fusion' in os.path.normpath(data_root).split(os.sep)


class FusionTransform:
    """Fusion images = scanpath (left half) + AOI sequence (right half), side by side.
    Each half gets its own augmentation, so the AOI half is never flipped or cropped
    and the two halves are never mixed. Output: 3 x size x (2 * size)."""
    def __init__(self, size, mean, std, jitter):
        sp = [transforms.RandomResizedCrop(size=size, scale=(0.2, 1.)), transforms.RandomHorizontalFlip()]
        if jitter:
            sp.append(transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.4)], p=0.8))
        self.scan = transforms.Compose(sp + [transforms.ToTensor()])
        self.aoi = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.08), ratio=(4.0, 12.0), value=0)])
        self.norm = transforms.Normalize(mean=mean, std=std)

    def __call__(self, img):
        w, h = img.size
        left, right = img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))
        return self.norm(torch.cat([self.scan(left), self.aoi(right)], dim=2))


def train_transform(data_root, size, mean, std, jitter=False):
    """Training augmentation.

    Scanpaths and fixation maps: random resized crop + horizontal flip, as in ConASD
    (+ colour jitter for the SupCon encoder).
    AOI sequences: no flip (it would reverse time), no crop (it could remove whole
    region rows) and no colour jitter (colour carries the meaning). Instead, a small
    shift in time and random masking of short time segments are used.
    """
    if is_fusion(data_root):
        return FusionTransform(size, mean, std, jitter)
    if 'aoi_sequence' in os.path.normpath(data_root).split(os.sep):
        return transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.08), ratio=(4.0, 12.0), value=0),
            transforms.Normalize(mean=mean, std=std),
        ])
    t = [transforms.RandomResizedCrop(size=size, scale=(0.2, 1.)), transforms.RandomHorizontalFlip()]
    if jitter:
        t.append(transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.4)], p=0.8))
    return transforms.Compose(t + [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])


def eval_transform(size, mean, std, data_root=None):
    """Deterministic transform for validation and test (no random crop).
    Fusion images (two images side by side) keep their 1:2 shape."""
    wide = data_root is not None and is_fusion(data_root)
    return transforms.Compose([
        transforms.Resize((size, 2 * size) if wide else (size, size),
                          interpolation=transforms.InterpolationMode.NEAREST if wide
                          else transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Class index: ASD = 1 (positive class), TD = 0. ImageFolder would order the
# folders alphabetically (ASD = 0, TD = 1), so the order is set here.
CLASSES = ['TD', 'ASD']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


class EyeImageFolder(datasets.ImageFolder):
    """ImageFolder with a fixed class index: TD = 0, ASD = 1."""

    def find_classes(self, directory):
        found = sorted(e.name for e in os.scandir(directory) if e.is_dir())
        if set(found) != set(CLASSES):
            raise FileNotFoundError(f'{directory}: expected class folders {CLASSES}, found {found}')
        return list(CLASSES), dict(CLASS_TO_IDX)


# ---------------------------------------------------------------- stabilising small-sample training
def class_weights(dataset, device):
    """Inverse-frequency class weights for the cross-entropy loss (mean weight = 1)."""
    counts = np.bincount([t for _, t in dataset.samples], minlength=len(dataset.classes)).astype(float)
    w = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def freeze_bn(module):
    """Keep BatchNorm layers in eval mode (running mean / variance from SupCon are not
    overwritten by tiny, noisy batches during fine-tuning). Their weights still train."""
    for m in module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def val_score(df, metric):
    """Model-selection score on the validation predictions (image level).
    auc: area under the ROC curve; bal_acc: balanced accuracy at 0.5; acc: accuracy."""
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
    y, p = df['true'].to_numpy(), df['prob_class1'].to_numpy()
    if metric == 'auc':
        return roc_auc_score(y, p) if len(set(y)) > 1 else 0.5
    if metric == 'bal_acc':
        return balanced_accuracy_score(y, (p >= 0.5).astype(int))
    return accuracy_score(y, (p >= 0.5).astype(int))
