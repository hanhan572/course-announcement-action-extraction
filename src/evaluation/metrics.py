"""Evaluate sentence labels, strict spans, complete records, and date normalization."""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.data.records import read_jsonl
from src.data.validate import DATE_RE, validate_records

from .validate_predictions import validate_predictions


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _prf(tp, predicted, gold):
    return {'precision': _ratio(tp, predicted), 'recall': _ratio(tp, gold),
            'f1': _ratio(2 * tp, predicted + gold), 'true_positive': tp,
            'predicted_count': predicted, 'gold_count': gold}


def action_metrics(gold, predictions):
    tn = fp = fn = tp = 0
    for actual, predicted in zip(gold, predictions, strict=True):
        if actual:
            tp += predicted
            fn += 1 - predicted
        else:
            fp += predicted
            tn += 1 - predicted
    total = tn + fp + fn + tp
    return {**_prf(tp, tp + fp, tp + fn), 'accuracy': _ratio(tp + tn, total),
            'confusion_matrix': [[tn, fp], [fn, tp]], 'n_sentences': total,
            'n_positive_sentences': tp + fn}


def canonical_normalized(value):
    if value is None or DATE_RE.fullmatch(value):
        return value
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.isoformat(timespec='seconds')


def _entities(row):
    return {e['entity_id']: (e['type'], e['start'], e['end']) for e in row['entities']}


def _records(row, entities, dates):
    records = set()
    for record in row['task_records']:
        _, *task_span = entities[record['task_entity_id']]
        deadline = entities.get(record['deadline_entity_id'])
        deadline_span = deadline[1:] if deadline else None
        normalized = canonical_normalized(record['deadline_normalized'])
        records.add((*task_span, deadline_span, normalized))
        if deadline:
            dates[deadline].add(normalized)
    return records


def _normalization(matched, gold_dates, predicted_dates):
    resolvable = correct = unresolved = ambiguous = ambiguous_correct = unscored = 0
    for span in matched:
        expected = gold_dates.get(span, set())
        actual = predicted_dates.get(span, set())
        unresolved += not actual or actual == {None}
        if not expected:
            unscored += 1
        elif expected == {None}:
            ambiguous += 1
            ambiguous_correct += actual == {None}
        elif len(expected) == 1:
            resolvable += 1
            correct += actual == expected
        else:
            unscored += 1
    return {'matched_span_count': len(matched), 'resolvable_gold_count': resolvable,
            'correct_resolvable_count': correct, 'accuracy': _ratio(correct, resolvable),
            'unresolved_prediction_count': unresolved, 'ambiguous_gold_count': ambiguous,
            'correct_ambiguous_count': ambiguous_correct,
            'ambiguous_accuracy': _ratio(ambiguous_correct, ambiguous), 'unscored_gold_count': unscored}


def evaluate(gold_records: list[dict], predictions: list[dict]) -> dict:
    """Score predictions; PRF and accuracy are 0.0 when their denominator is zero."""
    validate_predictions(gold_records, predictions)
    errors = validate_records(gold_records)
    if errors:
        aid, issues = next(iter(errors.items()))
        raise ValueError(f'Invalid gold record {aid}: {issues}')
    prediction_by_id = {row['announcement_id']: row for row in predictions}
    true_actions, predicted_actions = [], []
    gold_spans, pred_spans, gold_tasks, pred_tasks = set(), set(), set(), set()
    gold_dates, pred_dates = {}, {}
    exact = exact_with_tasks = announcements_with_tasks = 0
    for gold in gold_records:
        aid = gold['announcement_id']
        pred = prediction_by_id[aid]
        labels = {s['sentence_id']: s['predicted_actionable'] for s in pred['sentences']}
        for sentence in gold['sentences']:
            true_actions.append(sentence['actionable'])
            predicted_actions.append(labels[sentence['sentence_id']])
        for row, spans, tasks, dates in ((gold, gold_spans, gold_tasks, gold_dates),
                                        (pred, pred_spans, pred_tasks, pred_dates)):
            entities = _entities(row)
            spans.update((aid, *span) for span in entities.values())
            local_dates = defaultdict(set)
            local = _records(row, entities, local_dates)
            tasks.update((aid, *record) for record in local)
            dates.update({(aid, *span): values for span, values in local_dates.items()})
            if row is gold:
                expected = local
        exact += expected == local
        announcements_with_tasks += bool(expected)
        exact_with_tasks += bool(expected) and expected == local

    span_scores = {'overall': _prf(len(gold_spans & pred_spans), len(pred_spans), len(gold_spans))}
    for kind in ('TASK', 'DEADLINE'):
        expected = {span for span in gold_spans if span[1] == kind}
        actual = {span for span in pred_spans if span[1] == kind}
        span_scores[kind] = _prf(len(expected & actual), len(actual), len(expected))
    matched_deadlines = {span for span in gold_spans & pred_spans if span[1] == 'DEADLINE'}
    count = len(gold_records)
    return {'action_classification': action_metrics(true_actions, predicted_actions),
            'entity_extraction': span_scores,
            'task_records': {**_prf(len(gold_tasks & pred_tasks), len(pred_tasks), len(gold_tasks)),
                             'accuracy': _ratio(exact, count), 'exact_announcement_count': exact,
                             'n_announcements': count, 'n_announcements_with_gold_tasks': announcements_with_tasks,
                             'accuracy_with_gold_tasks': _ratio(exact_with_tasks, announcements_with_tasks),
                             'exact_with_gold_tasks_count': exact_with_tasks},
            'deadline_normalization': _normalization(matched_deadlines, gold_dates, pred_dates)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        scores = evaluate(read_jsonl(args.gold), read_jsonl(args.predictions))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(scores, indent=2) + '\n', encoding='utf-8')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'Evaluation failed: {exc}\n')


if __name__ == '__main__':
    main()
