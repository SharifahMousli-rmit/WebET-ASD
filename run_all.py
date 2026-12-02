"""
Runs the full ConASD experiment on WebGaze-ASD (works on Windows, Mac and Linux):
for each image type and each training size (10, 20, 50, 100, 200 shots, full):
  1. ML baselines (DT, SVM, LR, AdaBoost)
  2. ResNet-50 + cross-entropy
  3. ConASD: SupCon encoder, then classifier (fine-tuned, as in the paper)
and writes summary tables at the end.

  python run_all.py --dataset_root path/to/WebGaze-ASD
  python run_all.py --reps scanpath --sizes fewshot/200shot train_full --epochs 100
  python run_all.py --quick          # 2 epochs, resnet18: only to check that everything runs
For 5-fold cross-validation use cv_all.py (it calls this script once per fold).
"""
import argparse
import os
import subprocess
import sys

SIZES = ['fewshot/10shot', 'fewshot/20shot', 'fewshot/50shot', 'fewshot/100shot',
         'fewshot/200shot', 'train_full']


def run(cmd):
    print('\n>>>', ' '.join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default=None, help='WebGaze-ASD folder; needed once to build splits')
    ap.add_argument('--splits', default='datasets')
    ap.add_argument('--reps', nargs='+', default=['scanpath', 'fixation_map', 'aoi_sequence'])
    ap.add_argument('--sizes', nargs='+', default=SIZES)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--model', default='resnet50')
    ap.add_argument('--stem', default='cifar', choices=['cifar', 'imagenet'],
                    help='imagenet: downsample at the start, for GPUs with < 12 GB memory')
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--size', type=int, default=224, help='input size; smaller (e.g. 128) needs less GPU memory')
    ap.add_argument('--skip', nargs='*', default=[], choices=['ml', 'ce', 'conasd'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--results_root', default='results')
    ap.add_argument('--pretrained', action='store_true', help='ImageNet weights for ResNet+CE and the ConASD encoder')
    ap.add_argument('--temp', type=float, default=0.01, help='SupCon temperature (0.1 is the usual value)')
    ap.add_argument('--n_views', type=int, default=2, help='augmented views per image in SupCon')
    ap.add_argument('--supcon_lr', type=float, default=0.001,
                    help='learning rate of the SupCon stage (0.0001 recommended with --pretrained)')
    ap.add_argument('--probe', action='store_true',
                    help='ConASD classifier on a frozen encoder (linear probe) instead of fine-tuning')
    ap.add_argument('--save_root', default='save')
    ap.add_argument('--cv_fold', type=int, default=None, help='build the splits for this cross-validation fold')
    ap.add_argument('--fewshot_seed', type=int, default=None, help='seed for the few-shot draw (new splits only)')
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.model, a.size, a.batch_size = 2, 'resnet18', 64, 8

    missing = [r for r in a.reps if not os.path.isdir(os.path.join(a.splits, r))]
    if missing:
        if a.dataset_root is None:
            sys.exit('give --dataset_root the first time, to build the splits')
        cv = ['--cv_fold', str(a.cv_fold)] if a.cv_fold is not None else []
        cv += ['--fewshot_seed', str(a.fewshot_seed)] if a.fewshot_seed is not None else []
        run(['prepare_splits.py', '--dataset_root', a.dataset_root, '--out', a.splits, '--reps', *missing] + cv)

    common = ['--epochs', str(a.epochs), '--batch_size', str(a.batch_size), '--model', a.model,
              '--num_workers', str(a.num_workers), '--size', str(a.size), '--stem', a.stem]
    res = ['--results_root', a.results_root]
    pt = ['--pretrained'] if a.pretrained else []
    for rep in a.reps:
        root = os.path.join(a.splits, rep)
        if 'ml' not in a.skip:
            run(['ml_baselines.py', '--data_root', root, '--sizes', *a.sizes] + res)
        for size in a.sizes:
            if 'ce' not in a.skip:
                run(['main_ce.py', '--data_root', root, '--train_set', size] + common + res + pt)
            if 'conasd' not in a.skip:
                run(['main_supcon.py', '--data_root', root, '--train_set', size,
                     '--save_freq', str(a.epochs), '--save_root', a.save_root,
                     '--temp', str(a.temp), '--n_views', str(a.n_views),
                     '--learning_rate', str(a.supcon_lr)] + common + pt)
                shots = size.replace('fewshot/', '').replace('/', '_')
                name = 'SupCon_{}_{}_{}_lr_{}_bsz_{}_temp_{}_trial_0'.format(rep, shots, a.model, a.supcon_lr, a.batch_size, a.temp)
                name += ('_views{}'.format(a.n_views) if a.n_views != 2 else '') + ('_pt' if a.pretrained else '')
                ckpt = os.path.join(a.save_root, 'SupCon', name, 'last.pth')
                run(['main_linear.py', '--data_root', root, '--train_set', size, '--ckpt', ckpt,
                     ] + ([] if a.probe else ['--finetune']) + common + res)
    run(['summarize.py'] + res)


if __name__ == '__main__':
    main()
