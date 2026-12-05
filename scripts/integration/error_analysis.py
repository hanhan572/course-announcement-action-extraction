"""Post-hoc error analysis on the authentic test set (run after evaluate_all).

Sampling method: exhaustive. Every authentic announcement (290) is scored for all three models, and every
error is assigned to rule-based categories defined in this file (classification, extraction, linking,
normalization, context). Categories are cue-based heuristics, not human judgements; representative examples
are drawn with a fixed seed (42) for the qualitative write-up. Nothing here feeds back into any model.

    python -m scripts.integration.error_analysis
"""

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data.records import read_jsonl, tokenize
from src.neural.vocab import Vocabulary, norm_token

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / 'results/final'
MODELS = ('keyword_rule', 'tfidf_logreg', 'bilstm')
PRED = {'keyword_rule': 'results/baselines/test_keyword_rule.jsonl',
        'tfidf_logreg': 'results/baselines/test_tfidf_logreg.jsonl',
        'bilstm': 'results/neural/test_bilstm.jsonl'}
OPTIONAL = re.compile(r"\b(?:optional|may|can|could|feel free|welcome to|encouraged?|recommend(?:ed)?|"
                      r"if you (?:want|wish|like|are interested)|extra[- ]credit|suggest(?:ed)?)\b", re.I)
NEGATION = re.compile(r"\b(?:not|no|don't|do not|doesn't|never|no need|cancel(?:l)?ed|won't)\b|n't\b", re.I)
CONDITION = re.compile(r"\b(?:if|unless|students who|those who|anyone who|in case)\b", re.I)
DIRECTIVE = re.compile(r"\b(?:please|must|should|need(?:s)? to|have to|required|make sure|remember to|"
                       r"don't forget|due)\b", re.I)
DATEISH = re.compile(r"\d|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|mon|tue|wed|thu|fri|sat|sun|"
                     r"today|tomorrow|tonight|week|noon|midnight|pm|am)\w*\b", re.I)
SHORT = 220


def clip(text):
    text = ' '.join(text.split())
    return text if len(text) <= SHORT else text[:SHORT - 3] + '...'


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def records(row):
    ents = {e['entity_id']: e for e in row['entities']}
    out = set()
    for r in row['task_records']:
        t = ents[r['task_entity_id']]
        d = ents.get(r['deadline_entity_id'])
        out.add(((t['start'], t['end']), (d['start'], d['end']) if d else None, r['deadline_normalized']))
    return out


def analyse(gold, pred, model, vocab, inputs_by_id):
    rows = []
    text = gold['text']
    sent_text = {s['sentence_id']: s['text'] for s in gold['sentences']}
    aid = gold['announcement_id']
    plabel = {s['sentence_id']: s['predicted_actionable'] for s in pred['sentences']}

    def add(level, category, sid, gold_out, pred_out):
        rows.append({'model': model, 'announcement_id': aid, 'level': level, 'category': category,
                     'sentence_id': sid, 'sentence': clip(sent_text.get(sid, '')) if sid is not None else '',
                     'gold': gold_out, 'predicted': pred_out})

    for s in gold['sentences']:
        y, p = s['actionable'], plabel[s['sentence_id']]
        if y == p:
            continue
        if p and not y:
            cat = ('fp_optional_instruction' if OPTIONAL.search(s['text']) else
                   'fp_negation' if NEGATION.search(s['text']) else 'fp_informational_other')
        else:
            cat = ('fn_conditional_requirement' if CONDITION.search(s['text']) else
                   'fn_implicit_or_soft_instruction' if not DIRECTIVE.search(s['text']) else 'fn_explicit_instruction')
        add('classification', cat, s['sentence_id'], y, p)
        if model == 'bilstm':
            toks = [norm_token(t) for t, _, _ in tokenize(s['text'])]
            if toks and sum(t not in vocab.stoi for t in toks) / len(toks) >= 0.15:
                add('context', 'out_of_vocabulary_wording', s['sentence_id'], y, p)

    for etype in ('TASK', 'DEADLINE'):
        g = [(e['start'], e['end'], e['sentence_id']) for e in gold['entities'] if e['type'] == etype]
        p = [(e['start'], e['end'], e['sentence_id']) for e in pred['entities'] if e['type'] == etype]
        for span in g:
            if any(span[:2] == q[:2] for q in p):
                continue
            hit = [q for q in p if overlap(span, q)]
            cat = f'{etype.lower()}_boundary' if hit else f'{etype.lower()}_missed'
            add('extraction', cat, span[2], text[span[0]:span[1]], text[hit[0][0]:hit[0][1]] if hit else '')
        for q in p:
            if any(q[:2] == span[:2] or overlap(span, q) for span in g):
                continue
            if etype == 'TASK':
                cat = 'task_spurious_in_' + ('gold_actionable' if gold['sentences'][q[2]]['actionable']
                                             else 'gold_informational') + '_sentence'
            else:
                cat = 'deadline_unrelated_date_extracted' if DATEISH.search(text[q[0]:q[1]]) else 'deadline_spurious_other'
            add('extraction', cat, q[2], '', text[q[0]:q[1]])

    g_ents = {e['entity_id']: e for e in gold['entities']}
    g_rec, p_rec = records(gold), records(pred)
    p_by_task = defaultdict(set)
    for t, d, n in p_rec:
        p_by_task[t].add((d, n))
    for r in gold['task_records']:
        t = g_ents[r['task_entity_id']]
        d = g_ents.get(r['deadline_entity_id'])
        key = ((t['start'], t['end']), (d['start'], d['end']) if d else None, r['deadline_normalized'])
        if key in p_rec or key[0] not in p_by_task:
            continue  # correct, or the task span itself was wrong (counted under extraction)
        pd = p_by_task[key[0]]
        pspans = {x[0] for x in pd}
        sid = t['sentence_id']
        gtxt = f"{t['text']} -> {d['text'] if d else None} ({r['deadline_normalized']})"
        ptxt = '; '.join(f"{text[x[0][0]:x[0][1]] if x[0] else None} ({x[1]})" for x in sorted(pd, key=str))
        if key[1] is None:
            add('linking', 'deadline_linked_but_gold_has_none', sid, gtxt, ptxt)
        elif key[1] in pspans:
            vague = r['deadline_normalized'] is None
            add('normalization', 'ambiguous_date_resolved' if vague else 'wrong_normalized_date', sid, gtxt, ptxt)
        elif pspans == {None}:
            add('linking', 'missing_deadline_link', sid, gtxt, ptxt)
        else:
            add('linking', 'wrong_task_deadline_association', sid, gtxt, ptxt)
        if d and d['sentence_id'] != t['sentence_id']:
            add('context', 'cross_sentence_reference_error', sid, gtxt, ptxt)
    if len(gold['task_records']) >= 2 and g_rec != p_rec:
        add('context', 'multiple_task_announcement_not_exact', None, len(g_rec), len(p_rec))
    if g_rec != p_rec and model == 'bilstm':
        gated = [e for e in pred['entities'] if e['type'] == 'TASK' and not plabel[e['sentence_id']]]
        if gated:
            add('context', 'task_in_sentence_classified_informational', gated[0]['sentence_id'], '', len(gated))
    return rows


def main():
    gold = read_jsonl(ROOT / 'data/processed/test_gold.jsonl')
    inputs = {r['announcement_id']: r for r in read_jsonl(ROOT / 'data/processed/test_inputs.jsonl')}
    vocab = Vocabulary.load(ROOT / 'models/neural/vocabulary.json')
    preds = {m: {p['announcement_id']: p for p in read_jsonl(ROOT / path)} for m, path in PRED.items()}
    rows = []
    exact = defaultdict(dict)
    for g in gold:
        for m in MODELS:
            p = preds[m][g['announcement_id']]
            rows.extend(analyse(g, p, m, vocab, inputs))
            exact[g['announcement_id']][m] = records(g) == records(p)
    fields = ['model', 'announcement_id', 'level', 'category', 'sentence_id', 'sentence', 'gold', 'predicted']
    with open(FINAL / 'error_analysis.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    counts = Counter((r['level'], r['category'], r['model']) for r in rows)
    cats = sorted({(lvl, c) for lvl, c, _ in counts})
    with open(FINAL / 'error_category_summary.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['level', 'category', *MODELS])
        for lvl, c in cats:
            w.writerow([lvl, c, *(counts[lvl, c, m] for m in MODELS)])

    rng = random.Random(42)
    with_tasks = [g for g in gold if g['task_records']]
    neural_only = [g for g in with_tasks if exact[g['announcement_id']]['bilstm']
                   and not any(exact[g['announcement_id']][m] for m in MODELS[:2])]
    classical_only = [g for g in with_tasks if not exact[g['announcement_id']]['bilstm']
                      and any(exact[g['announcement_id']][m] for m in MODELS[:2])]
    lines = ['# Error examples (authentic test set)', '',
             'Generated by `scripts/integration/error_analysis.py` after the final evaluation. All 290 authentic '
             'announcements were analysed exhaustively for all three models; categories are assigned by the cue-based '
             'rules in that script (heuristic, not human judgements). Examples below are drawn with a fixed seed (42), '
             'up to 2 per category, from the anonymized `test_inputs.jsonl` text (sentences clipped to '
             f'{SHORT} characters). Full rows: `error_analysis.csv`; counts: `error_category_summary.csv`.', '',
             f'- Announcements with at least one gold task: {len(with_tasks)}',
             f'- Exactly correct by BiLSTM but by neither classical model: {len(neural_only)}',
             f'- Exactly correct by at least one classical model but not by BiLSTM: {len(classical_only)}', '']
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r['level'], r['category']].append(r)
    for lvl, c in cats:
        sample = rng.sample(by_cat[lvl, c], min(2, len(by_cat[lvl, c])))
        n = {m: counts[lvl, c, m] for m in MODELS}
        lines += [f'## {lvl} / {c}', '', 'Counts: ' + ', '.join(f'{m} {v}' for m, v in n.items()), '']
        for r in sample:
            lines += [f'- **{r["model"]}**, `{r["announcement_id"]}` sentence {r["sentence_id"]}: '
                      f'"{r["sentence"]}"  ', f'  gold: `{r["gold"]}` | predicted: `{r["predicted"]}`']
        lines.append('')

    def show(g):
        ents = {e['entity_id']: e for e in g['entities']}
        gold_items = [f"{ents[r['task_entity_id']]['text']} -> {r['deadline_normalized']}" for r in g['task_records']]
        out = [f'- `{g["announcement_id"]}`: gold records {gold_items}']
        for m in MODELS:
            p = preds[m][g['announcement_id']]
            pe = {e['entity_id']: e for e in p['entities']}
            items = [f"{pe[r['task_entity_id']]['text']} -> {r['deadline_normalized']}" for r in p['task_records']]
            out.append(f'  - {m} ({"exact" if exact[g["announcement_id"]][m] else "not exact"}): {items}')
        return out

    lines += ['## BiLSTM exact, both classical models not exact (random sample of up to 4)', '']
    for g in rng.sample(neural_only, min(4, len(neural_only))):
        lines += show(g)
    lines += ['', '## A classical model exact, BiLSTM not exact (random sample of up to 4)', '']
    for g in rng.sample(classical_only, min(4, len(classical_only))):
        lines += show(g)
    (FINAL / 'error_examples.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{len(rows)} error rows; {len(cats)} categories')


if __name__ == '__main__':
    main()
