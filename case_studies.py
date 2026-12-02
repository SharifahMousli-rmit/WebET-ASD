"""
Model-level case studies for the benchmark: which children a model ranks
correctly or wrongly, how these children differ (age, data quality, where they
looked), and which clips carry the most information.

Works directly on the existing cross-validation results (test_predictions.csv of
every fold and draw); no retraining and no saved models are needed.

  python case_studies.py --dataset_root path/to/WebGaze-ASD --cv_root cv_imagenet ^
         --method ConASD --rep aoi_sequence --size 10shot

Each child's score = mean predicted probability of ASD over his/her clips,
averaged over the few-shot draws found (draws 0, 1, 2; train_full has draw 0 only).

A child is "correctly ranked" when the model puts him/her on the right side of
most children of the other group (ASD: score above more than half of the TD
children; TD: score below more than half of the ASD children). This needs no
threshold, in line with child-level AUC.

Outputs (in --out, default case_studies/<method>_<rep>_<size>):
  children.csv            one row per child: label, score, rank, correct, age,
                          gender, quality, fixation-time share per region
  cases.csv               four case children (most clearly correct ASD and TD,
                          most clearly wrong ASD and TD)
  correct_vs_wrong.csv    correctly vs wrongly ranked children, within each group
                          (median and Mann-Whitney p for age, quality, region shares)
  per_clip_auc.csv        child-level AUC of each clip on its own (mean, SD over draws)
  fig_cases.png/pdf       where the four case children looked vs their group
  fig_per_clip_auc.png/pdf
  summary.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REG = ['eyes', 'mouth', 'face_rest', 'body_gesture', 'nonsocial_object_text', 'background']
REG_NAME = dict(zip(REG, ['Eyes', 'Mouth', 'Rest of face', 'Body & gestures', 'Objects & text', 'Background']))
CLIP = {'1_woman': 'Woman', '2_girl': 'Girl', '3_boy_mom': 'Boy & mother', '4_twin_brothers': 'Twin brothers',
        '5_letterB': 'Letter B', '6_boy_therapist': 'Boy & therapist', '7_girl_eid': 'Girl (Eid)',
        '8_kid_number_6': 'Number 6', '9_siblings': 'Siblings', '10_shapes': 'Shapes'}
NAME = {'ResNet_CE': 'ResNet-50+CE', 'ConASD': 'ConASD'}
GRADE = {'Good': 1, 'Very Good': 2, 'Perfect': 3}


def load(root, method, rep, size, draws):
    rows = []
    for dr in draws:
        for k in range(5):
            f = root / 'results_cv' / f'fold{k}_draw{dr}' / method / rep / size / 'test_predictions.csv'
            if f.exists():
                rows.append(pd.read_csv(f).assign(fold=k, draw=dr))
    if not rows:
        sys.exit(f'no test_predictions.csv for {method}/{rep}/{size} under {root / "results_cv"}')
    d = pd.concat(rows, ignore_index=True)
    d['participant_id'] = d['image'].str.split('_').str[0]
    d['clip'] = d['image'].str.replace('.png', '', regex=False).str.split('_', n=1).str[1]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True)
    ap.add_argument('--cv_root', default='cv_imagenet')
    ap.add_argument('--method', default='ConASD', choices=['ConASD', 'ResNet_CE'])
    ap.add_argument('--rep', default='aoi_sequence')
    ap.add_argument('--size', default='10shot', help='10shot, 20shot, 50shot, 100shot or train_full')
    ap.add_argument('--draws', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--ages', type=int, nargs='+', default=None,
                    help='choose the four cases only among children of these ages, e.g. --ages 5 6 '
                         '(scores and ranks are still among all children)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root, ds = Path(a.cv_root), Path(a.dataset_root)
    out = Path(a.out or f'case_studies/{a.method}_{a.rep}_{a.size}' + (f'_age{"-".join(map(str, a.ages))}' if a.ages else ''))
    out.mkdir(parents=True, exist_ok=True)
    name = NAME[a.method]

    d = load(root, a.method, a.rep, a.size, a.draws)
    draws = sorted(d['draw'].unique())

    # ---------------- one row per child
    per_draw = d.groupby(['participant_id', 'draw']).agg(true=('true', 'first'), p=('prob_class1', 'mean')).reset_index()
    kid = per_draw.groupby('participant_id').agg(true=('true', 'first'), score=('p', 'mean'),
                                                 score_sd=('p', 'std'), n_draws=('p', 'size')).reset_index()
    meta = pd.read_csv(ds / 'derived' / 'ml_metadata.csv', sep=';')
    m = meta.groupby('participant_id').agg(label=('label', 'first'), age=('age', 'first'), gender=('gender', 'first'),
                                            quality_grade=('quality_grade', 'first'),
                                            fixations_per_clip=('n_fixations', 'mean')).reset_index()
    q = pd.read_csv(ds / 'quality_stats.csv', sep=';').groupby('participant_id').agg(
        sampling_rate=('sampling_rate', 'mean'), gaze_on_screen=('gaze_on_screen', 'mean')).reset_index()
    fx = pd.read_csv(ds / 'derived' / 'fixations_regions.csv', sep=';')
    share = fx.pivot_table(index='participant_id', columns='region', values='duration_ms', aggfunc='sum', fill_value=0)
    share = share.reindex(columns=REG, fill_value=0)
    share = share.div(share.sum(axis=1), axis=0).add_prefix('share_').reset_index()
    kid = kid.merge(m, on='participant_id', how='left').merge(q, on='participant_id', how='left') \
             .merge(share, on='participant_id', how='left')
    kid['quality_num'] = kid['quality_grade'].map(GRADE)

    asd_s, td_s = kid.loc[kid.true == 1, 'score'].values, kid.loc[kid.true == 0, 'score'].values
    kid['beats_other_group'] = [(td_s < s).mean() + 0.5 * (td_s == s).mean() if t == 1 else
                                (asd_s > s).mean() + 0.5 * (asd_s == s).mean() for s, t in zip(kid.score, kid.true)]
    kid['correct'] = kid['beats_other_group'] > 0.5
    kid['rank'] = kid['score'].rank(ascending=False, method='min').astype(int)
    kid = kid.sort_values('score', ascending=False)
    kid.round(4).to_csv(out / 'children.csv', index=False)
    auc = roc_auc_score(kid.true, kid.score)
    # same basis as the per-clip AUC: one child-level AUC per draw (pooled over folds), then the mean
    auc_draw = np.mean([roc_auc_score(g.true, g.p) for _, g in per_draw.groupby('draw')])

    # ---------------- four cases
    asd, td = kid[kid.true == 1], kid[kid.true == 0]
    pool = kid[kid.age.isin(a.ages)] if a.ages else kid
    ca, ct = pool[pool.true == 1], pool[pool.true == 0]
    if len(ca) < 2 or len(ct) < 2:
        sys.exit(f'too few children of ages {a.ages}: ASD {len(ca)}, TD {len(ct)}')
    cases = pd.DataFrame([dict(case='ASD, correct', **ca.iloc[0].to_dict()),
                          dict(case='TD, correct', **ct.iloc[-1].to_dict()),
                          dict(case='ASD, misclassified', **ca.iloc[-1].to_dict()),
                          dict(case='TD, misclassified', **ct.iloc[0].to_dict())])
    cases.round(4).to_csv(out / 'cases.csv', index=False)

    # ---------------- correct vs wrong within each group
    feats = ['age', 'quality_num', 'sampling_rate', 'gaze_on_screen', 'fixations_per_clip'] + [f'share_{r}' for r in REG]
    cw = []
    for lab, g in [('ASD', asd), ('TD', td)]:
        ok, bad = g[g.correct], g[~g.correct]
        for f in feats:
            p = mannwhitneyu(ok[f].dropna(), bad[f].dropna()).pvalue if len(ok) > 1 and len(bad) > 1 else np.nan
            cw.append(dict(group=lab, feature=f, n_correct=len(ok), n_wrong=len(bad),
                           median_correct=ok[f].median(), median_wrong=bad[f].median(), mwu_p=p))
    cw = pd.DataFrame(cw)
    cw.round(4).to_csv(out / 'correct_vs_wrong.csv', index=False)

    # ---------------- per-clip AUC (one AUC per draw, then mean and SD)
    pc = []
    for (c, dr), g in d.groupby(['clip', 'draw']):
        if g.true.nunique() == 2:
            pc.append(dict(clip=c, draw=dr, auc=roc_auc_score(g.true, g.prob_class1)))
    pc = pd.DataFrame(pc).groupby('clip')['auc'].agg(['mean', 'std', 'size']).reset_index() \
        .rename(columns={'mean': 'auc_mean', 'std': 'auc_sd', 'size': 'n_draws'}).sort_values('auc_mean', ascending=False)
    pc['clip_name'] = pc['clip'].map(CLIP).fillna(pc['clip'])
    pc.round(4).to_csv(out / 'per_clip_auc.csv', index=False)

    # ---------------- figures
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(pc.clip_name, pc.auc_mean, yerr=pc.auc_sd.fillna(0), color='#5b8db8', capsize=3)
    ax.axhline(0.5, color='grey', ls='--', lw=1)
    ax.set_ylabel('Child-level AUC'); ax.set_ylim(0.3, 1)
    ax.set_title(f'{name}, {a.rep.replace("_", " ")}, {a.size}: AUC of each clip on its own', fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'fig_per_clip_auc.png', dpi=200); fig.savefig(out / 'fig_per_clip_auc.pdf')
    plt.close(fig)

    grp = kid.groupby('label')[[f'share_{r}' for r in REG]].mean()
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
    x = np.arange(len(REG))
    for axx, (_, r) in zip(axs.ravel(), cases.iterrows()):
        lab = r['label']
        axx.bar(x - 0.2, grp.loc[lab].values, 0.4, color='#c8c8c8', label=f'{lab} group mean')
        axx.bar(x + 0.2, [r[f'share_{k}'] for k in REG], 0.4, color='#d1495b' if lab == 'ASD' else '#2e86ab',
                label=r['participant_id'])
        axx.set_xticks(x); axx.set_xticklabels([REG_NAME[k] for k in REG], rotation=35, ha='right', fontsize=8)
        axx.set_title(f'{r["case"]}: {r["participant_id"]}, age {int(r["age"])}, {r["quality_grade"]}\n'
                      f'score {r["score"]:.2f}, rank {int(r["rank"])} of {len(kid)}', fontsize=9, loc='left')
        axx.legend(frameon=False, fontsize=7)
    for axx in axs[:, 0]:
        axx.set_ylabel('Share of fixation time')
    fig.suptitle(f'{name}, {a.rep.replace("_", " ")}, {a.size}: case children vs their group (all clips)'
                 + (f', cases aged {"-".join(map(str, a.ages))}' if a.ages else ''), fontsize=10)
    fig.tight_layout(); fig.savefig(out / 'fig_cases.png', dpi=200); fig.savefig(out / 'fig_cases.pdf')
    plt.close(fig)

    # ---------------- summary
    L = [f'{name}, {a.rep}, {a.size}, draws {draws}: child-level AUC of the averaged scores {auc:.3f}',
         f'child-level AUC per draw (all clips, pooled over folds), mean over draws: {auc_draw:.3f} '
         f'(compare with the per-clip AUCs below)',
         f'correctly ranked: ASD {asd.correct.sum()}/{len(asd)}, TD {td.correct.sum()}/{len(td)}',
         '', 'cases:']
    if a.ages:
        L.append(f'  (cases chosen among children aged {a.ages}: ASD {len(ca)}, TD {len(ct)}; '
                 f'correctly ranked ASD {ca.correct.sum()}, TD {ct.correct.sum()})')
    L += [f'  {r.case}: {r.participant_id} (age {int(r.age)}, {r.gender}, {r.quality_grade}), score {r.score:.2f}, '
          f'rank {int(r.rank)}/{len(kid)}, ' + ', '.join(f'{REG_NAME[k]} {getattr(r, "share_" + k):.0%}' for k in REG)
          for r in cases.itertuples()]
    L += ['', 'correct vs wrongly ranked children (median correct / wrong, Mann-Whitney p), p < .10 only:']
    sig = cw[cw.mwu_p < 0.10]
    L += [f'  {r.group}: {r.feature} {r.median_correct:.3g} / {r.median_wrong:.3g}, p = {r.mwu_p:.3f}'
          for r in sig.itertuples()] or ['  none']
    L += ['', 'per-clip AUC (mean over draws):']
    L += [f'  {r.clip_name}: {r.auc_mean:.2f}' + (f' (SD {r.auc_sd:.2f})' if r.n_draws > 1 else '') for r in pc.itertuples()]
    txt = '\n'.join(L)
    open(out / 'summary.txt', 'w').write(txt)
    print(txt + f'\n\nfiles written to {out}')


if __name__ == '__main__':
    main()