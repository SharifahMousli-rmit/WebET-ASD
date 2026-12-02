"""
Classical baselines from the ConASD paper (DT, SVM, LR, AdaBoost) on flattened
image pixels, using the same splits as ConASD. Runs on CPU in a few minutes.

Example:
  python ml_baselines.py --data_root datasets/scanpath
  (runs all training sizes: 10, 20, 50, 100, 200 shots and the full training set)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from evaluate import metrics, best_threshold

TRAIN_SETS = ['fewshot/10shot', 'fewshot/20shot', 'fewshot/50shot', 'fewshot/100shot',
              'fewshot/200shot', 'train_full']


def load(folder, size):
    X, y, names = [], [], []
    classes = ['TD', 'ASD']   # class index TD = 0, ASD = 1 (positive class), as in util.EyeImageFolder
    for c, name in enumerate(classes):
        for f in sorted((Path(folder) / name).glob('*.png')):
            img = Image.open(f).convert('RGB')
            w, h = img.size                                  # fusion images are twice as wide: keep the shape
            img = img.resize((size * w // h, size), Image.NEAREST)   # keep colour (AOI sequences)
            X.append(np.asarray(img, dtype=np.float32).ravel() / 255)
            y.append(c)
            names.append(f.name)
    return np.array(X), np.array(y), names


def models(seed):
    return {
        'DT': DecisionTreeClassifier(random_state=seed),
        'SVM': make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        'AdaBoost': AdaBoostClassifier(random_state=seed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--img_size', type=int, default=32, help='images resized to size x size, greyscale')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--results_root', default='results')
    ap.add_argument('--sizes', nargs='+', default=TRAIN_SETS, help='training sets to run (default: all)')
    a = ap.parse_args()
    rep = os.path.basename(os.path.normpath(a.data_root))
    Xte, yte, nte = load(os.path.join(a.data_root, 'test'), a.img_size)
    Xva, yva, nva = load(os.path.join(a.data_root, 'val'), a.img_size)
    pid = pd.Series(nte).str.split('_').str[0]
    pid_va = pd.Series(nva).str.split('_').str[0]
    kid_mean = lambda ids, y, p: pd.DataFrame({'pid': ids, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'first'), p=('p', 'mean'))
    rows, preds = [], []
    for ts in a.sizes:
        Xtr, ytr, _ = load(os.path.join(a.data_root, ts), a.img_size)
        shots = ts.replace('fewshot/', '')
        for name, m in models(a.seed).items():
            m.fit(Xtr, ytr)
            prob = m.predict_proba(Xte)[:, 1]
            pred = (prob >= 0.5).astype(int)
            preds.append(pd.DataFrame({'train_size': shots, 'model': name, 'image': nte,
                                       'participant_id': pid, 'true': yte, 'prob_class1': prob}))
            img = metrics(yte, pred, prob)
            kid = kid_mean(pid, yte, prob)
            chi = metrics(kid['y'], (kid['p'] >= 0.5).astype(int), kid['p'])
            # thresholds chosen on the validation set (best balanced accuracy)
            pva = m.predict_proba(Xva)[:, 1]
            t_img = best_threshold(yva, pva)
            vk = kid_mean(pid_va, yva, pva)
            t_kid = best_threshold(vk['y'], vk['p'])
            img_t = metrics(yte, (prob >= t_img).astype(int), prob)
            chi_t = metrics(kid['y'], (kid['p'] >= t_kid).astype(int), kid['p'])
            rows.append({'representation': rep, 'train_size': shots, 'model': name, 'n_train': len(ytr),
                         'threshold_image': round(t_img, 4), 'threshold_child': round(t_kid, 4),
                         **{f'img_{k}': v for k, v in img.items()},
                         **{f'child_{k}': v for k, v in chi.items()},
                         **{f'tunedimg_{k}': v for k, v in img_t.items()},
                         **{f'tunedchild_{k}': v for k, v in chi_t.items()}})
            print(rep, shots, name, '| child AUC', chi['auc'], '| bal. acc 0.5:', chi['balanced_accuracy'],
                  f'tuned ({t_kid:.2f}):', chi_t['balanced_accuracy'])
    out = Path(a.results_root) / 'ML_baselines'
    out.mkdir(parents=True, exist_ok=True)
    # keep the results of other training sizes already in the files (runs with other --sizes)
    def merge(new, f):
        if f.exists():
            old = pd.read_csv(f)
            old = old[~old['train_size'].astype(str).isin(set(new['train_size'].astype(str)))]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(f, index=False)
    merge(pd.DataFrame(rows), out / f'{rep}.csv')
    (out / 'predictions').mkdir(exist_ok=True)
    merge(pd.concat(preds), out / 'predictions' / f'{rep}.csv')


if __name__ == '__main__':
    main()