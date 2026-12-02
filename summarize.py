"""
Collects all results into one table like Table 2 of the ConASD paper.
  python summarize.py --results_root results
Writes results/summary_{image,child}_level.csv            (threshold 0.5)
   and results/summary_{image,child}_level_tuned.csv      (threshold chosen on the validation set)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ORDER = ['10shot', '20shot', '50shot', '100shot', '200shot', 'train_full']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_root', default='results')
    a = ap.parse_args()
    root = Path(a.results_root)
    rows = []
    for f in root.glob('*/*/*/results.json'):          # <method>/<rep>/<shots>/results.json
        method, rep, shots = f.parts[-4:-1]
        r = json.load(open(f))
        for lvl in ['image_level', 'child_level', 'image_level_tuned', 'child_level_tuned']:
            if lvl in r:
                rows.append({'level': lvl, 'representation': rep, 'train_size': shots,
                             'model': {'ConASD': 'ConASD', 'ResNet_CE': 'ResNet-50+CE'}.get(method, method),
                             **r[lvl]})
    for f in (root / 'ML_baselines').glob('*.csv'):
        d = pd.read_csv(f, sep=None, engine='python')
        if not {'representation', 'train_size', 'model'} <= set(d.columns):
            print(f'skipped {f}: not an ML results table (columns: {list(d.columns)[:5]})')
            continue
        for lvl, p in [('image_level', 'img_'), ('child_level', 'child_'),
                       ('image_level_tuned', 'tunedimg_'), ('child_level_tuned', 'tunedchild_')]:
            cols = {c: c[len(p):] for c in d.columns if c.startswith(p)}
            dd = d[['representation', 'train_size', 'model'] + list(cols)].rename(columns=cols)
            rows += [dict(level=lvl, **r) for r in dd.to_dict('records')]
    df = pd.DataFrame(rows)
    if df.empty:
        print('no results found'); return
    df['train_size'] = pd.Categorical(df['train_size'], ORDER, ordered=True)
    models = ['DT', 'SVM', 'LR', 'AdaBoost', 'ResNet-50+CE', 'ConASD']
    df['model'] = pd.Categorical(df['model'], models, ordered=True)
    cols = ['representation', 'train_size', 'model', 'accuracy', 'balanced_accuracy', 'precision_macro',
            'recall_macro', 'f1_macro', 'f1_weighted', 'auc']
    for lvl in ['image_level', 'child_level', 'image_level_tuned', 'child_level_tuned']:
        d = df[df['level'] == lvl]
        if d.empty:
            continue
        d = d.sort_values(['representation', 'train_size', 'model'])[[c for c in cols if c in d.columns]]
        d.to_csv(root / f'summary_{lvl}.csv', index=False)
        print(f'\n=== {lvl} ===')
        print(d.to_string(index=False))


if __name__ == '__main__':
    main()
