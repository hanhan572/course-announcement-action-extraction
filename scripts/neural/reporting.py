"""Validation figures for the selected BiLSTM models."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE = '#2a6fdb', '#e8871e'


def _curves(path: Path, history: list[dict], score_label: str, title: str):
    epochs = [h['epoch'] for h in history]
    best = max(history, key=lambda h: h['validation_score'])['epoch']
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(epochs, [h['train_loss'] for h in history], '-o', ms=3, color=BLUE, label='train')
    a.plot(epochs, [h['validation_loss'] for h in history], '-s', ms=3, color=ORANGE, label='validation')
    a.set(xlabel='Epoch', ylabel='Loss', title='Loss')
    a.legend(frameon=False)
    b.plot(epochs, [h['validation_score'] for h in history], '-o', ms=3, color=ORANGE)
    b.axvline(best, color='grey', ls='--', lw=1)
    b.text(best, b.get_ylim()[0], f' best epoch {best}', va='bottom', fontsize=9, color='grey')
    b.set(xlabel='Epoch', ylabel=score_label, title=f'Synthetic validation {score_label}')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_neural(results: Path, cls_history, tag_history, val_scores):
    _curves(results / 'fig01_classifier_learning_curves.png', cls_history, 'action F1 (t=0.5)',
            'BiLSTM action classifier (selected configuration)')
    _curves(results / 'fig02_tagger_learning_curves.png', tag_history, 'strict span F1',
            'BiLSTM BIO tagger (selected configuration)')
    cm = val_scores['action_classification']['confusion_matrix']
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha='center', va='center',
                    color='white' if cm[i][j] > max(map(max, cm)) / 2 else 'black', fontsize=13)
    ax.set_xticks([0, 1], ['informational', 'actionable'])
    ax.set_yticks([0, 1], ['informational', 'actionable'])
    ax.set(xlabel='Predicted', ylabel='Gold', title='BiLSTM, synthetic validation')
    fig.tight_layout()
    fig.savefig(results / 'fig03_validation_confusion_matrix.png', dpi=200)
    plt.close(fig)
