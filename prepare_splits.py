#!/usr/bin/env python3
"""
prepare_splits.py
=================
Builds ImageFolder-style splits of the WebGaze-ASD images for ConASD.

Split is BY CHILD (70% train / 10% validation / 20% test, stratified by
group), so all images of a child are in one split only. Few-shot training
sets (k images per class) are sampled from the training split only.

The split is fixed. By default it is read from derived/split_children.csv in
the dataset (the split used in the paper), so that results can be compared.
  --split_file other.csv   use another split file (participant_id, split)
  --random_split           ignore the file and draw a new split with --seed
  --fewshot_seed S         draw other few-shot images (same children, same split)
  --cv_fold K              5-fold cross-validation: the test set is fold K of the `fold`
                           column of derived/ml_metadata.csv (child-level, stratified);
                           about 10% of all children of each group, drawn from the other
                           folds, are the validation set, the rest are training
The few-shot samples are drawn with --seed (default 42), so they are also fixed.

Output, for each representation (scanpath, fixation_map, aoi_sequence):
  datasets/<rep>/train_full/{ASD,TD}/...
  datasets/<rep>/fewshot/{10,20,50,100,200}shot/{ASD,TD}/...
  datasets/<rep>/val/{ASD,TD}/...
  datasets/<rep>/test/{ASD,TD}/...
  datasets/<rep>/norm.json        mean/std of the training images
  datasets/split_children.csv     which child is in which split

Run:
  python prepare_splits.py --dataset_root path/to/WebGaze-ASD --out datasets
  python prepare_splits.py --dataset_root path/to/WebGaze-ASD --out datasets_seed1 --random_split --seed 1
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPS = ['scanpath', 'fixation_map', 'aoi_sequence']
SHOTS = [10, 20, 50, 100, 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True, help='folder WebGaze-ASD')
    ap.add_argument('--out', default='datasets')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--reps', nargs='+', default=REPS)
    ap.add_argument('--split_file', default=None,
                    help='CSV with participant_id and split (train_full / val / test); '
                         'default: derived/split_children.csv of the dataset')
    ap.add_argument('--random_split', action='store_true', help='draw a new split with --seed instead')
    ap.add_argument('--cv_fold', type=int, default=None, help='cross-validation: test = this fold (0-4)')
    ap.add_argument('--fewshot_seed', type=int, default=None,
                    help='seed for drawing the few-shot images (default: --seed); change it to repeat few-shot draws')
    a = ap.parse_args()
    root, out = Path(a.dataset_root), Path(a.out)
    rng = np.random.default_rng(a.seed)

    meta = pd.read_csv(root / 'derived' / 'ml_metadata.csv', sep=';')
    kids = meta.drop_duplicates('participant_id')[['participant_id', 'label']]

    # child-level split, stratified by group
    sf = Path(a.split_file) if a.split_file else root / 'derived' / 'split_children.csv'
    if a.cv_fold is not None:
        fold = meta.drop_duplicates('participant_id').set_index('participant_id')['fold']
        if a.cv_fold not in set(fold):
            raise SystemExit(f'fold {a.cv_fold} not in ml_metadata (folds {sorted(set(fold))})')
        r2 = np.random.default_rng(a.seed + a.cv_fold)
        split = {}
        for g, d in kids.groupby('label'):
            n_va = round(0.1 * len(d))
            ids = d['participant_id'].to_numpy()
            test = ids[fold.loc[ids].to_numpy() == a.cv_fold]
            rest = np.array([i for i in ids if i not in set(test)])
            r2.shuffle(rest)
            split.update({pid: 'test' for pid in test})
            split.update({pid: ('val' if i < n_va else 'train_full') for i, pid in enumerate(rest)})
        print(f'cross-validation: test = fold {a.cv_fold}')
    elif not a.random_split and sf.exists():
        sp = pd.read_csv(sf, sep=None, engine='python')
        split = dict(zip(sp['participant_id'], sp['split']))
        missing = set(kids['participant_id']) - set(split)
        bad = set(split.values()) - {'train_full', 'val', 'test'}
        if missing or bad:
            raise SystemExit(f'split file {sf}: missing children {sorted(missing)[:5]} / unknown splits {bad}')
        print(f'split read from {sf}')
    else:
        if a.split_file:
            raise SystemExit(f'split file not found: {sf}')
        split = {}
        for g, d in kids.groupby('label'):
            ids = d['participant_id'].to_numpy().copy()
            rng.shuffle(ids)
            n = len(ids)
            n_tr, n_va = round(0.7 * n), round(0.1 * n)
            for i, pid in enumerate(ids):
                split[pid] = 'train_full' if i < n_tr else ('val' if i < n_tr + n_va else 'test')
        print(f'new random split, seed {a.seed}')
    meta['split'] = meta['participant_id'].map(split)
    out.mkdir(parents=True, exist_ok=True)
    kids.assign(split=kids['participant_id'].map(split)).to_csv(out / 'split_children.csv', sep=';', index=False)
    print(pd.crosstab(meta.drop_duplicates('participant_id')['split'],
                      meta.drop_duplicates('participant_id')['label']).rename_axis('children'))
    print(pd.crosstab(meta['split'], meta['label']).rename_axis('images'))

    # few-shot samples (same image ids for every representation); own seed so they do not
    # depend on whether the split was read from a file or drawn
    rng = np.random.default_rng(a.seed if a.fewshot_seed is None else a.fewshot_seed)
    train = meta[meta['split'] == 'train_full']
    fewshot = {}
    for k in SHOTS:
        sel = []
        for g, d in train.groupby('label'):
            if k > len(d):
                raise ValueError(f'{k} shots > {len(d)} training images of {g}')
            sel += list(rng.choice(d['image_id'].to_numpy(), size=k, replace=False))
        fewshot[k] = set(sel)

    for rep in a.reps:
        src = root / 'derived' / rep
        dst = out / rep
        if dst.exists():
            shutil.rmtree(dst)
        for _, r in meta.iterrows():
            f = src / r['label'] / f"{r['image_id']}.png"
            targets = [dst / r['split'] / r['label']]
            if r['split'] == 'train_full':
                targets += [dst / 'fewshot' / f'{k}shot' / r['label'] for k in SHOTS if r['image_id'] in fewshot[k]]
            for t in targets:
                t.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, t / f.name)
        # mean / std of training images (RGB, 0-1), as used by Normalize
        s, s2, n = np.zeros(3), np.zeros(3), 0
        for f in (dst / 'train_full').rglob('*.png'):
            x = np.asarray(Image.open(f).convert('RGB'), dtype=np.float64) / 255
            s += x.sum((0, 1)); s2 += (x ** 2).sum((0, 1)); n += x.shape[0] * x.shape[1]
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
        std[std < 1e-3] = 1.0   # empty channel (e.g. blue in scanpaths): avoid division by 0
        json.dump({'mean': mean.round(5).tolist(), 'std': std.round(5).tolist()},
                  open(dst / 'norm.json', 'w'))
        print(f'{rep}: mean {mean.round(5).tolist()} std {std.round(5).tolist()}')


if __name__ == '__main__':
    main()
