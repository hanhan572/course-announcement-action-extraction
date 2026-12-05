"""Regenerate the final presentation figures from the CSV/JSON files in results/final/.

    python -m scripts.integration.make_figures
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / 'results/final'
MODELS = ('keyword_rule', 'tfidf_logreg', 'bilstm')
LABEL = {'keyword_rule': 'Keyword rules', 'tfidf_logreg': 'TF-IDF + LogReg', 'bilstm': 'GloVe + BiLSTM'}
COLOR = {'keyword_rule': '#8c8c8c', 'tfidf_logreg': '#2a6fdb', 'bilstm': '#e8871e'}
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})


def read_csv(name):
    with open(FINAL / name, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ci_lookup():
    path = FINAL / 'bootstrap_ci.csv'
    if not path.exists():
        return {}
    return {(r['model'], r['metric']): (float(r['ci95_low']), float(r['ci95_high'])) for r in read_csv(path.name)}


def grouped(ax, metrics, names, rows, ci):
    width = 0.26
    for i, m in enumerate(MODELS):
        row = next(r for r in rows if r['model'] == m)
        vals = [float(row[k]) for k in metrics]
        xs = [j + (i - 1) * width for j in range(len(metrics))]
        err = None
        if all((m, k) in ci for k in metrics):
            err = [[v - ci[m, k][0] for v, k in zip(vals, metrics)], [ci[m, k][1] - v for v, k in zip(vals, metrics)]]
        ax.bar(xs, vals, width, color=COLOR[m], label=LABEL[m], yerr=err, capsize=3, error_kw={'lw': 1})
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(metrics)), names)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FINAL / name, dpi=200, bbox_inches='tight')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axis('off')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)

    def box(x, y, w, h, text, color='#eef3fb'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=color, ec='#555555', lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', (x2, y2), (x1, y1), arrowprops={'arrowstyle': '->', 'color': '#444444'})

    box(0.1, 2.1, 1.7, 1.0, 'Announcement\ntext + posted_at\n+ timezone', '#f6f6f6')
    box(2.2, 2.1, 1.7, 1.0, 'Supplied sentence\nboundaries + shared\nregex tokenizer', '#f6f6f6')
    arrow(1.8, 2.6, 2.2, 2.6)
    box(4.4, 3.9, 3.2, 1.0, 'Keyword & rule classifier\n(Royce)', '#e9e9e9')
    box(4.4, 2.6, 3.2, 1.0, 'TF-IDF + logistic regression\n(Royce, threshold 0.65)', '#dde8fb')
    box(4.4, 0.4, 3.2, 1.9, 'GloVe 6B-100d embeddings\n↓\nBiLSTM sentence classifier\n+ BiLSTM BIO tagger\n(announcement context)',
        '#fde6cc')
    for y in (4.4, 3.1, 1.35):
        arrow(3.9, 2.6, 4.4, y)
    box(8.0, 3.25, 1.7, 1.65, 'Shared rule-based\nTASK / DEADLINE\nspan extraction', '#eef3fb')
    arrow(7.6, 4.4, 8.0, 4.1)
    arrow(7.6, 3.1, 8.0, 3.7)
    box(8.0, 0.9, 1.7, 1.6, 'BIO decoding\n+ task-filtering\npolicy', '#fde6cc')
    arrow(7.6, 1.35, 8.0, 1.7)
    box(10.1, 2.0, 1.8, 1.4, "Shared linker\nbuild_task_records\n+ normalize_deadline", '#eef3fb')
    arrow(9.7, 4.0, 10.1, 3.1)
    arrow(9.7, 1.7, 10.1, 2.3)
    ax.text(11.0, 1.45, '↓', ha='center', fontsize=14)
    ax.text(11.0, 0.95, 'JSONL predictions\n→ shared evaluator\n→ to-do list', ha='center', va='center', fontsize=9)
    ax.set_title('Implemented system: three models, one post-processing and evaluation stack', fontsize=12)
    save(fig, 'fig07_system_architecture.png')


def main():
    rows = read_csv('model_comparison.csv')
    ci = ci_lookup()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped(ax, ['action_precision', 'action_recall', 'action_f1'], ['Precision', 'Recall', 'F1'], rows, ci)
    ax.set_title('Action classification on authentic test (actionable = positive)')
    ax.set_ylabel('Score')
    save(fig, 'fig01_model_classification_comparison.png')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped(ax, ['task_span_f1', 'deadline_span_f1', 'overall_span_f1'], ['TASK', 'DEADLINE', 'Overall'], rows, ci)
    ax.set_title('Strict span F1 on authentic test (exact start/end match)')
    ax.set_ylabel('F1')
    save(fig, 'fig02_span_f1_comparison.png')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped(ax, ['record_f1', 'complete_record_accuracy', 'complete_record_accuracy_with_gold_tasks'],
            ['Task-record F1', 'Complete-record\naccuracy (all)', 'Complete-record accuracy\n(gold-task announcements)'],
            rows, ci)
    ax.set_title('End-to-end task records on authentic test')
    ax.set_ylabel('Score')
    save(fig, 'fig03_complete_record_comparison.png')

    shift = read_csv('validation_test_comparison.csv')
    metrics = ['action_f1', 'overall_span_f1', 'record_f1', 'complete_record_accuracy']
    names = ['Action F1', 'Span F1', 'Record F1', 'Complete-record acc.']
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4), sharey=True)
    for ax, k, name in zip(axes, metrics, names):
        for m in MODELS:
            r = next(x for x in shift if x['model'] == m and x['metric'] == k)
            ax.plot([0, 1], [float(r['synthetic_validation']), float(r['authentic_test'])], '-o',
                    color=COLOR[m], label=LABEL[m], lw=2)
        ax.set_xticks([0, 1], ['Synthetic\nvalidation', 'Authentic\ntest'])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(0, 1.02)
        ax.set_title(name)
    axes[0].set_ylabel('Score')
    axes[0].legend(frameon=False, loc='lower left', fontsize=9)
    fig.suptitle('Synthetic-to-real generalization (same models, same evaluator)')
    save(fig, 'fig04_synthetic_real_generalization.png')

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, m in zip(axes, MODELS):
        cm = json.loads((FINAL / f'test_{m}_metrics.json').read_text())['action_classification']['confusion_matrix']
        ax.imshow(cm, cmap='Blues')
        top = max(map(max, cm))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha='center', va='center', fontsize=13,
                        color='white' if cm[i][j] > top / 2 else 'black')
        ax.set_xticks([0, 1], ['info', 'action'])
        ax.set_yticks([0, 1], ['info', 'action'])
        ax.set(xlabel='Predicted', ylabel='Gold', title=LABEL[m])
    fig.suptitle('Authentic test sentence confusion matrices')
    save(fig, 'fig05_test_confusion_matrices.png')

    summary = read_csv('error_category_summary.csv')
    summary = [r for r in summary if r['level'] in ('classification', 'extraction', 'linking', 'normalization')]
    summary.sort(key=lambda r: -sum(int(r[m]) for m in MODELS))
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(summary) + 1.5))
    ys = range(len(summary))
    h = 0.26
    for i, m in enumerate(MODELS):
        ax.barh([y + (i - 1) * h for y in ys], [int(r[m]) for r in summary], h, color=COLOR[m], label=LABEL[m])
    ax.set_yticks(list(ys), [f"{r['category'].replace('_', ' ')} ({r['level'][:5]}.)" for r in summary], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Error count on authentic test (290 announcements)')
    ax.legend(frameon=False, loc='lower right')
    ax.set_title('Error categories (rule-based categorization)')
    save(fig, 'fig06_error_category_distribution.png')
    architecture()
    print('Figures written to results/final/')


if __name__ == '__main__':
    main()
