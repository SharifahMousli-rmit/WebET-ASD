"""Shared evaluation: metrics at image and child level, confusion matrix, t-SNE.

Results are given at two decision thresholds:
  * 0.5 (the default of every classifier), and
  * a threshold chosen on the VALIDATION set, the one with the best balanced accuracy
    (separately at image and at child level). The test set is never used to choose it.
A model can rank children well (high AUC) but put all of them on one side of 0.5;
the validation threshold corrects this without touching the test set.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)


@torch.no_grad()
def predict(loader, forward, device):
    """forward(images) -> (logits, embeddings). Returns DataFrame + embeddings."""
    rows, embs = [], []
    paths = [p for p, _ in loader.dataset.samples]
    i = 0
    for images, labels in loader:
        logits, emb = forward(images.to(device))
        prob = torch.softmax(logits, 1)[:, 1].cpu().numpy()
        pred = logits.argmax(1).cpu().numpy()
        for j in range(len(labels)):
            rows.append({'image': os.path.basename(paths[i]), 'true': int(labels[j]),
                         'pred': int(pred[j]), 'prob_class1': float(prob[j])})
            i += 1
        embs.append(emb.cpu().numpy())
    df = pd.DataFrame(rows)
    df['participant_id'] = df['image'].str.split('_').str[0]
    return df, np.concatenate(embs)


def best_threshold(y, prob):
    """Threshold with the best balanced accuracy (ties: the one closest to 0.5)."""
    y, prob = np.asarray(y), np.asarray(prob)
    if len(np.unique(y)) < 2:
        return 0.5
    u = np.unique(prob)
    cands = np.unique(np.r_[0.5, (u[:-1] + u[1:]) / 2, u[0] - 1e-6, u[-1] + 1e-6])
    scores = np.array([balanced_accuracy_score(y, (prob >= t).astype(int)) for t in cands])
    best = cands[scores == scores.max()]
    return float(best[np.argmin(np.abs(best - 0.5))])


def by_child(df):
    """Child level: mean probability over the child's clips."""
    return df.groupby('participant_id').agg(true=('true', 'first'), prob_class1=('prob_class1', 'mean'))


def metrics(y, p, prob):
    out = {'accuracy': accuracy_score(y, p), 'balanced_accuracy': balanced_accuracy_score(y, p)}
    for avg in ['macro', 'weighted']:
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=avg, zero_division=0)
        out.update({f'precision_{avg}': pr, f'recall_{avg}': rc, f'f1_{avg}': f1})
    try:
        out['auc'] = roc_auc_score(y, prob)
    except ValueError:
        out['auc'] = float('nan')
    return {k: round(float(v), 4) for k, v in out.items()}


def report(df, emb, class_to_idx, out_dir, title, val_df=None):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'test_predictions.csv'), index=False)
    kid = by_child(df)
    kid['pred'] = (kid['prob_class1'] >= 0.5).astype(int)
    res = {'image_level': metrics(df['true'], df['pred'], df['prob_class1']),
           'child_level': metrics(kid['true'], kid['pred'], kid['prob_class1'])}
    if val_df is not None:
        val_df.to_csv(os.path.join(out_dir, 'val_predictions.csv'), index=False)
        t_img = best_threshold(val_df['true'], val_df['prob_class1'])
        vk = by_child(val_df)
        t_kid = best_threshold(vk['true'], vk['prob_class1'])
        res['image_level_tuned'] = metrics(df['true'], (df['prob_class1'] >= t_img).astype(int), df['prob_class1'])
        kid['pred_tuned'] = (kid['prob_class1'] >= t_kid).astype(int)
        res['child_level_tuned'] = metrics(kid['true'], kid['pred_tuned'], kid['prob_class1'])
        res['threshold_image'], res['threshold_child'] = round(t_img, 4), round(t_kid, 4)
    res['n_test_images'] = len(df)
    res['n_test_children'] = len(kid)
    res['class_to_idx'] = class_to_idx
    json.dump(res, open(os.path.join(out_dir, 'results.json'), 'w'), indent=2)

    names = [k for k, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
    panels = [(df['true'], df['pred'], 'image level, threshold 0.5'),
              (kid['true'], kid['pred'], 'child level, threshold 0.5')]
    if 'pred_tuned' in kid:
        panels.append((kid['true'], kid['pred_tuned'], f"child level, threshold {res['threshold_child']:.2f}"))
    fig, ax = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4))
    for a, (yt, yp, lab) in zip(ax, panels):
        ConfusionMatrixDisplay(confusion_matrix(yt, yp, labels=[0, 1]),
                               display_labels=names).plot(ax=a, cmap='Blues', colorbar=False)
        a.set_title(lab, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=200)
    plt.close(fig)

    if len(emb) > 5:
        z = TSNE(n_components=2, perplexity=min(30, len(emb) - 1), random_state=42).fit_transform(emb)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for c, name in enumerate(names):
            m = df['true'].to_numpy() == c
            ax.scatter(z[m, 0], z[m, 1], s=10, alpha=0.6, label=name)
        ax.legend(frameon=False)
        ax.set_title(f't-SNE of test embeddings: {title}')
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'tsne_test.png'), dpi=200)
        plt.close(fig)
    print(json.dumps(res, indent=2))
    return res


def plot_curves(hist, out_dir):
    h = pd.DataFrame(hist)
    h.to_csv(os.path.join(out_dir, 'training_history.csv'), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h['epoch'], h['train_acc'], label='train'); ax[0].plot(h['epoch'], h['val_acc'], label='validation')
    ax[0].set_title('Accuracy (%)'); ax[0].legend()
    ax[1].plot(h['epoch'], h['train_loss'], label='train'); ax[1].plot(h['epoch'], h['val_loss'], label='validation')
    ax[1].set_title('Loss'); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=200)
    plt.close(fig)
