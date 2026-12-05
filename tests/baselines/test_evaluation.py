from copy import deepcopy

import pytest

from src.data.records import build_record, to_test_input
from src.evaluation.metrics import canonical_normalized, evaluate
from src.evaluation.validate_predictions import validate_predictions


def from_gold(gold):
    ids = {entity['entity_id']: f'p{idx}' for idx, entity in enumerate(gold['entities'], 1)}
    return {
        'announcement_id': gold['announcement_id'], 'model_name': 'bilstm',
        'sentences': [{'sentence_id': s['sentence_id'], 'predicted_actionable': s['actionable']}
                      for s in gold['sentences']],
        'entities': [{**e, 'entity_id': ids[e['entity_id']]} for e in gold['entities']],
        'task_records': [
            {'task_entity_id': ids[r['task_entity_id']], 'deadline_entity_id': ids.get(r['deadline_entity_id']),
             'deadline_normalized': r['deadline_normalized']}
            for r in gold['task_records']],
    }


@pytest.fixture
def examples():
    records = []
    for aid, text, tasks in [
        ('one', 'Submit Homework 4. It is due tomorrow at noon.',
         [{'task_text': 'Submit Homework 4', 'deadline_text': 'tomorrow at noon',
           'deadline_normalized': '2026-12-04T12:00:00-05:00'}]),
        ('two', 'Complete the survey soon.',
         [{'task_text': 'Complete the survey', 'deadline_text': 'soon', 'deadline_normalized': None}]),
        ('three', 'Grades are posted.', []),
    ]:
        row, _ = build_record(aid, 'synthetic', aid, '2026-12-03T09:00:00-05:00', 'America/New_York', text, tasks)
        records.append(row)
    return records, [from_gold(r) for r in records]


def test_perfect_predictions_and_time_zone_equivalence(examples):
    gold, pred = examples
    pred[0]['task_records'][0]['deadline_normalized'] = '2026-12-04T17:00Z'
    result = evaluate(gold, list(reversed(pred)))
    assert result['action_classification']['confusion_matrix'] == [[2, 0], [0, 2]]
    assert result['entity_extraction']['overall']['f1'] == 1
    assert result['task_records']['f1'] == 1
    assert result['task_records']['accuracy_with_gold_tasks'] == 1
    assert result['deadline_normalization'] == {
        'matched_span_count': 2, 'resolvable_gold_count': 1, 'correct_resolvable_count': 1, 'accuracy': 1,
        'unresolved_prediction_count': 1, 'ambiguous_gold_count': 1, 'correct_ambiguous_count': 1,
        'ambiguous_accuracy': 1, 'unscored_gold_count': 0,
    }
    assert canonical_normalized('2026-12-04') != canonical_normalized('2026-12-04T00:00:00Z')
    assert canonical_normalized('2026-12-04T17:00') != canonical_normalized('2026-12-04T17:00:00Z')


def test_missing_task_wrong_span_and_false_positive(examples):
    gold, pred = examples
    pred[0]['entities'] = pred[0]['entities'][1:]
    pred[0]['task_records'] = []
    pred[0]['sentences'][0]['predicted_actionable'] = 0
    pred[1]['entities'][0].update(end=12, text='Complete the')
    pred[2]['sentences'][0]['predicted_actionable'] = 1
    pred[2]['entities'] = [{'entity_id': 'p1', 'sentence_id': 0, 'type': 'TASK',
                            'start': 0, 'end': 17, 'text': 'Grades are posted'}]
    pred[2]['task_records'] = [{'task_entity_id': 'p1', 'deadline_entity_id': None, 'deadline_normalized': None}]
    result = evaluate(gold, pred)
    assert result['action_classification']['confusion_matrix'] == [[1, 1], [1, 1]]
    assert result['action_classification']['f1'] == 0.5
    assert result['entity_extraction']['overall']['f1'] == 0.5
    assert result['entity_extraction']['TASK']['f1'] == result['task_records']['f1'] == 0
    assert result['task_records']['accuracy'] == 0
    assert result['deadline_normalization']['accuracy'] == 0
    assert result['deadline_normalization']['unresolved_prediction_count'] == 2


def test_wrong_deadline_and_normalized_value(examples):
    gold, pred = examples
    end = pred[0]['entities'][1]['end']
    pred[0]['entities'][1].update(start=end - 4, text='noon')
    pred[1]['task_records'][0]['deadline_normalized'] = '2026-12-04'
    result = evaluate(gold, pred)
    assert result['entity_extraction']['DEADLINE']['f1'] == 0.5
    assert result['task_records']['f1'] == 0
    assert result['task_records']['accuracy'] == pytest.approx(1 / 3)
    assert result['task_records']['accuracy_with_gold_tasks'] == 0
    assert result['deadline_normalization']['resolvable_gold_count'] == 0
    assert result['deadline_normalization']['ambiguous_accuracy'] == 0


def test_all_null_cannot_score_on_resolvable_deadlines(examples):
    gold, pred = examples
    for row in pred:
        for record in row['task_records']:
            record['deadline_normalized'] = None
    result = evaluate(gold, pred)
    assert result['deadline_normalization']['accuracy'] == 0
    assert result['deadline_normalization']['unresolved_prediction_count'] == 2
    assert result['task_records']['f1'] == 0.5


def test_no_tasks_and_zero_denominators(examples):
    gold, pred = examples
    result = evaluate(gold[-1:], pred[-1:])
    assert result['task_records']['accuracy'] == 1
    assert result['task_records']['accuracy_with_gold_tasks'] == 0
    assert result['entity_extraction']['overall']['precision'] == 0
    assert evaluate([], [])['task_records']['accuracy'] == 0


@pytest.mark.parametrize('defect', [
    'missing', 'extra', 'duplicate_announcement', 'missing_sentence', 'duplicate_sentence',
    'invalid_label', 'substring', 'bad_offset_type', 'duplicate_entity', 'bad_reference',
    'missing_task_record', 'bad_normalized_date', 'duplicate_pair', 'leaked_label', 'nan_probability',
])
def test_invalid_predictions_fail(examples, defect):
    gold, predictions = examples
    pred = predictions[0]
    if defect == 'missing':
        predictions.clear()
    elif defect == 'extra':
        predictions.append({**pred, 'announcement_id': 'extra'})
    elif defect == 'duplicate_announcement':
        predictions.append(deepcopy(pred))
    elif defect == 'missing_sentence':
        pred['sentences'].pop()
    elif defect == 'duplicate_sentence':
        pred['sentences'].append(deepcopy(pred['sentences'][0]))
    elif defect == 'invalid_label':
        pred['sentences'][0]['predicted_actionable'] = True
    elif defect == 'substring':
        pred['entities'][0]['text'] = 'different'
    elif defect == 'bad_offset_type':
        pred['entities'][0]['start'] = '0'
    elif defect == 'duplicate_entity':
        pred['entities'].append(deepcopy(pred['entities'][0]))
    elif defect == 'bad_reference':
        pred['task_records'][0]['deadline_entity_id'] = 'bad'
    elif defect == 'missing_task_record':
        pred['task_records'].clear()
    elif defect == 'bad_normalized_date':
        pred['task_records'][0]['deadline_normalized'] = 'tomorrow'
    elif defect == 'duplicate_pair':
        pred['task_records'].append(deepcopy(pred['task_records'][0]))
    elif defect == 'leaked_label':
        pred['sentences'][0]['actionable'] = 1
    elif defect == 'nan_probability':
        pred['sentences'][0]['action_probability'] = float('nan')
    with pytest.raises(ValueError):
        validate_predictions([to_test_input(r) for r in gold], predictions)
    with pytest.raises(ValueError):
        evaluate(gold, predictions)
