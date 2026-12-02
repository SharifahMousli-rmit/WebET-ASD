"""
5-fold cross-validation of all models on WebGaze-ASD, with repeated few-shot draws.

The folds are the `fold` column of derived/ml_metadata.csv: child-level and
stratified by group (about 11 ASD and 15 TD children per fold). For fold K:
  test        = the children of fold K (never used for training or model selection)
  validation  = about 10% of all children of each group, drawn from the other folds
  training    = the remaining children
Every child is in the test set exactly once.

Few-shot results depend on which images are drawn. --draws 0 1 2 repeats every
fold with three different few-shot draws (same children, same split; only the
few-shot images change). The full training set is the same in every draw, so it
is run in draw 0 only.

Each fold and draw has its own folders:
  datasets_cv/foldK_drawD   results_cv/foldK_drawD   save_cv/foldK_drawD
All other options are passed to run_all.py, e.g.

  python cv_all.py --dataset_root path/to/WebGaze-ASD --reps scanpath aoi_sequence ^
         --sizes fewshot/10shot fewshot/20shot --draws 0 1 2 --stem imagenet --epochs 50 --num_workers 0
  python cv_all.py --folds 3 4 --draws 2 ...   # only some folds / draws (e.g. to continue later)
  python cv_summarize.py                        # mean +- SD over all runs + paired ConASD vs ResNet test
"""
import argparse
import os
import subprocess
import sys

SIZES = ['fewshot/10shot', 'fewshot/20shot', 'fewshot/50shot', 'fewshot/100shot',
         'fewshot/200shot', 'train_full']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--draws', nargs='+', type=int, default=[0], help='few-shot draws to run, e.g. 0 1 2')
    ap.add_argument('--sizes', nargs='+', default=SIZES)
    ap.add_argument('--seed', type=int, default=42, help='few-shot seed of draw D = seed + 1000 * D')
    ap.add_argument('--cv_root', default='.', help='where datasets_cv, results_cv and save_cv are created')
    a, rest = ap.parse_known_args()
    for d in a.draws:
        sizes = a.sizes if d == 0 else [s for s in a.sizes if s.startswith('fewshot/')]
        if not sizes:
            continue
        for k in a.folds:
            name = f'fold{k}_draw{d}'
            print(f'\n################ fold {k}, draw {d} ################', flush=True)
            cmd = [sys.executable, 'run_all.py',
                   '--splits', os.path.join(a.cv_root, 'datasets_cv', name),
                   '--results_root', os.path.join(a.cv_root, 'results_cv', name),
                   '--save_root', os.path.join(a.cv_root, 'save_cv', name),
                   '--cv_fold', str(k), '--fewshot_seed', str(a.seed + 1000 * d),
                   '--sizes', *sizes] + rest
            subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, 'cv_summarize.py', '--cv_root', os.path.join(a.cv_root, 'results_cv')],
                   check=True)


if __name__ == '__main__':
    main()
