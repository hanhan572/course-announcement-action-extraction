"""Create the fixed, English-language synthetic validation charts."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODEL_LABELS = {'keyword_rule': 'Keyword rules', 'tfidf_logreg': 'TF-IDF + logistic regression'}
COLORS = ['#006D77', '#9C3D27']


def plot_validation(results, scores, coefficients):
    groups = ['Action classification', 'Entity spans', 'TASK spans', 'DEADLINE spans', 'Task records']
    fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
    position = np.arange(len(groups))
    for i, (name, metrics) in enumerate(scores.items()):
        spans = metrics['entity_extraction']
        values = [metrics['action_classification']['f1'], spans['overall']['f1'],
                  spans['TASK']['f1'], spans['DEADLINE']['f1'], metrics['task_records']['f1']]
        bars = ax.bar(position + (i - 0.5) * 0.34, values, 0.34, label=MODEL_LABELS[name], color=COLORS[i])
        ax.bar_label(bars, fmt='%.3f', padding=2, fontsize=8)
    ax.set(xticks=position, xticklabels=groups, ylabel='F1', ylim=(0, 1.15),
           title='Classical baselines on synthetic validation')
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(frameon=False, ncols=2, loc='upper center')
    fig.savefig(results / 'fig01_validation_f1.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout='constrained')
    upper = max(max(row) for metrics in scores.values() for row in metrics['action_classification']['confusion_matrix'])
    for ax, (name, metrics) in zip(axes, scores.items(), strict=True):
        matrix = np.array(metrics['action_classification']['confusion_matrix'])
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=upper)
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha='center', va='center',
                    color='white' if value > upper / 2 else '#142932')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Informational', 'Actionable'],
               yticklabels=['Informational', 'Actionable'], xlabel='Predicted', ylabel='Gold',
               title=MODEL_LABELS[name])
    fig.suptitle('Sentence classification on synthetic validation')
    fig.savefig(results / 'fig02_confusion_matrices.png', dpi=180)
    plt.close(fig)

    terms = sorted(coefficients, key=lambda row: row['coefficient'])
    terms = terms[:10] + terms[-10:]
    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    ax.barh([row['feature'] for row in terms], [row['coefficient'] for row in terms],
            color=[COLORS[row['direction'] == 'actionable'] for row in terms])
    ax.axvline(0, color='#253238', linewidth=0.8)
    ax.set(xlabel='Logistic regression coefficient', title='Most influential TF-IDF features')
    fig.savefig(results / 'fig03_tfidf_features.png', dpi=180)
    plt.close(fig)
