"""
Summary of the cross-validation (threshold 0.5), with repeated few-shot draws.

  python cv_summarize.py --cv_root results_cv

A run is one fold and one few-shot draw (folders foldK_drawD; old folders foldK
count as draw 0). Writes to results_cv/:
  cv_per_run.csv                   every metric of every model in every run
  cv_summary_child_level.csv       mean and SD over runs (child level)
  cv_summary_image_level.csv       mean and SD over runs (image level)
  cv_paired_conasd_vs_resnet.csv   ConASD vs ResNet-50+CE on the same runs
n_runs = number of runs found for that row (5 folds x number of draws).
pooled_auc (child level): AUC of all test children of the 5 folds together
(each child predicted by the model of its own fold), averaged over draws.
The paired test compares the child-level AUC of ConASD and ResNet-50+CE run by
run (same children, same training images): mean difference, number of runs won
by ConASD, and a two-sided Wilcoxon signed-rank test.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ORDER = ['10shot', '20shot', '50shot', '100shot', '200shot', 'train_full']
MODELS = ['DT', 'SVM', 'LR', 'AdaBoost', 'ResNet-50+CE', 'ConASD']
NAMES = {'ConASD': 'ConASD', 'ResNet_CE': 'ResNet-50+CE'}
METRICS = ['auc', 'balanced_accuracy', 'accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
KEY = ['representation', 'train_size', 'model']


def collect(root):
    rows, preds = [], []
    for fd in sorted(root.iterdir()):
        m = re.fullmatch(r'fold(\d+)(?:_draw(\d+))?', fd.name)
        if not (fd.is_dir() and m):
            continue
        run = dict(fold=int(m.group(1)), draw=int(m.group(2) or 0))
        for f in fd.glob('*/*/*/results.json'):            # <method>/<rep>/<shots>/results.json
            method, rep, shots = f.parts[-4:-1]
            r = json.load(open(f))
            for lvl in ['image_level', 'child_level']:
                rows.append({**run, 'level': lvl, 'representation': rep, 'train_size': shots,
                             'model': NAMES.get(method, method), **r[lvl]})
            p = f.parent / 'test_predictions.csv'
            if p.exists():
                preds.append(pd.read_csv(p).assign(**run, representation=rep, train_size=shots,
                                                   model=NAMES.get(method, method)))
        for f in (fd / 'ML_baselines').glob('*.csv'):
            d = pd.read_csv(f, sep=None, engine='python')
            if not {'representation', 'train_size', 'model'} <= set(d.columns):
                print(f'skipped {f}: not an ML results table (columns: {list(d.columns)[:5]})')
                continue
            for lvl, pre in [('image_level', 'img_'), ('child_level', 'child_')]:
                cols = {c: c[len(pre):] for c in d.columns if c.startswith(pre)}
                dd = d[KEY + list(cols)].rename(columns=cols)
                rows += [dict(**run, level=lvl, **r) for r in dd.to_dict('records')]
        for f in (fd / 'ML_baselines' / 'predictions').glob('*.csv'):
            preds.append(pd.read_csv(f).assign(**run, representation=f.stem))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def pooled_auc(preds):
    if preds.empty:
        return pd.DataFrame(columns=KEY + ['pooled_auc'])
    preds['participant_id'] = preds['participant_id'].astype(str)
    kid = preds.groupby(KEY + ['draw', 'fold', 'participant_id']).agg(
        true=('true', 'first'), prob=('prob_class1', 'mean')).reset_index()
    out = []
    for k, d in kid.groupby(KEY + ['draw']):
        if d['true'].nunique() == 2:
            out.append(dict(zip(KEY + ['draw'], k), auc=roc_auc_score(d['true'], d['prob'])))
    o = pd.DataFrame(out)
    return o.groupby(KEY)['auc'].mean().round(4).rename('pooled_auc').reset_index() if len(o) else o


def paired(df):
    d = df[(df['level'] == 'child_level') & df['model'].isin(['ConASD', 'ResNet-50+CE'])]
    w = d.pivot_table(index=['representation', 'train_size', 'fold', 'draw'], columns='model', values='auc')
    w = w.dropna()
    out = []
    for (rep, size), g in w.groupby(level=[0, 1]):
        diff = g['ConASD'] - g['ResNet-50+CE']
        p = wilcoxon(diff).pvalue if len(diff) >= 5 and (diff != 0).any() else np.nan
        out.append(dict(representation=rep, train_size=size, n_runs=len(diff),
                        conasd_auc=round(g['ConASD'].mean(), 4), resnet_auc=round(g['ResNet-50+CE'].mean(), 4),
                        mean_difference=round(diff.mean(), 4), sd_difference=round(diff.std(ddof=1), 4),
                        conasd_wins=int((diff > 0).sum()), wilcoxon_p=round(p, 4) if p == p else np.nan))
    o = pd.DataFrame(out)
    if len(o):
        o['train_size'] = pd.Categorical(o['train_size'], ORDER, ordered=True)
        o = o.sort_values(['representation', 'train_size'])
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cv_root', default='results_cv')
    a = ap.parse_args()
    root = Path(a.cv_root)
    df, preds = collect(root)
    if df.empty:
        print(f'no results found in {root}'); return
    df.sort_values(['level'] + KEY + ['fold', 'draw']).to_csv(root / 'cv_per_run.csv', index=False)
    pool = pooled_auc(preds)
    for lvl in ['child_level', 'image_level']:
        d = df[df['level'] == lvl]
        g = d.groupby(KEY)[METRICS]
        s = g.mean().add_suffix('_mean').join(g.std(ddof=1).add_suffix('_sd')).round(4)
        s['n_runs'] = g.size()
        s = s.reset_index()
        if lvl == 'child_level' and len(pool):
            s = s.merge(pool, on=KEY, how='left')
        s['train_size'] = pd.Categorical(s['train_size'], ORDER, ordered=True)
        s['model'] = pd.Categorical(s['model'], MODELS, ordered=True)
        s = s.sort_values(KEY)
        s.to_csv(root / f'cv_summary_{lvl}.csv', index=False)
        show = s[KEY].copy()
        for m in ['auc', 'balanced_accuracy', 'f1_macro']:
            show[m] = s[f'{m}_mean'].map('{:.2f}'.format) + ' ± ' + s[f'{m}_sd'].map('{:.2f}'.format)
        if 'pooled_auc' in s:
            show['pooled_auc'] = s['pooled_auc'].map('{:.2f}'.format)
        show['n_runs'] = s['n_runs']
        print(f'\n=== {lvl}: mean ± SD over runs (threshold 0.5) ===')
        print(show.to_string(index=False))
    pr = paired(df)
    if len(pr):
        pr.to_csv(root / 'cv_paired_conasd_vs_resnet.csv', index=False)
        print('\n=== ConASD vs ResNet-50+CE, child-level AUC, paired over runs ===')
        print(pr.to_string(index=False))


if __name__ == '__main__':
    main()
