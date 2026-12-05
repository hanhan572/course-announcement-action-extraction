"""Validate the shared JSONL prediction contract against supplied inputs."""

import argparse
from collections import defaultdict

from src.data.records import read_jsonl, tokenize
from src.data.validate import ENT_TYPES, _valid_norm

MODEL_NAMES = {'keyword_rule', 'tfidf_logreg', 'bilstm'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(rows, key, id_type, context):
    _require(isinstance(rows, list), f'{context}: expected a list')
    indexed = {}
    for row in rows:
        _require(isinstance(row, dict), f'{context}: expected an object')
        value = row.get(key)
        _require(type(value) is id_type and (id_type is int or bool(value)),
                 f'{context}: invalid {key}')
        _require(value not in indexed, f'{context}: duplicate {key} {value!r}')
        indexed[value] = row
    return indexed


def _same_ids(expected, actual, context):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    _require(not (missing or extra), f'{context}: missing {missing[:10]}, extra {extra[:10]}')


def _validate_announcement(source, prediction, context):
    _require(set(prediction) == {'announcement_id', 'model_name', 'sentences', 'entities', 'task_records'},
             f'{context}: invalid prediction fields')
    sentences = _index(source.get('sentences'), 'sentence_id', int, context + ' input sentences')
    labels = _index(prediction['sentences'], 'sentence_id', int, context + ' sentences')
    _same_ids(sentences, labels, context + ' sentences')
    for sid, label in labels.items():
        action = label.get('predicted_actionable')
        _require(type(action) is int and action in (0, 1), f'{context}: invalid action for sentence {sid}')
        _require(set(label) <= {'sentence_id', 'predicted_actionable', 'action_probability'},
                 f'{context}: unexpected sentence fields for sentence {sid}')
        if 'action_probability' in label:
            probability = label['action_probability']
            _require(type(probability) in (float, int) and 0 <= probability <= 1,
                     f'{context}: invalid probability for sentence {sid}')

    text = source['text']
    tokens = tokenize(text)
    starts = {start for _, start, _ in tokens}
    ends = {end for _, _, end in tokens}
    entities = _index(prediction['entities'], 'entity_id', str, context + ' entities')
    spans = []
    for eid, entity in entities.items():
        _require(set(entity) == {'entity_id', 'sentence_id', 'type', 'start', 'end', 'text'},
                 f'{context}: invalid fields for entity {eid}')
        sid, start, end = entity['sentence_id'], entity['start'], entity['end']
        _require(type(sid) is int and sid in sentences, f'{context}: invalid sentence for entity {eid}')
        _require(isinstance(entity['type'], str) and entity['type'] in ENT_TYPES,
                 f'{context}: invalid entity type for {eid}')
        sentence = sentences[sid]
        _require(type(start) is int and type(end) is int
                 and 0 <= sentence['start'] <= start < end <= sentence['end'] <= len(text)
                 and start in starts and end in ends and entity['text'] == text[start:end],
                 f'{context}: invalid span, text, or token boundary for entity {eid}')
        spans.append((start, end, eid))
    ordered = sorted(spans)
    for previous, current in zip(ordered, ordered[1:]):
        _require(previous[1] <= current[0], f'{context}: overlapping entities {previous[2]} and {current[2]}')

    records = prediction['task_records']
    _require(isinstance(records, list), f'{context}: expected task_records list')
    deadlines_by_task = defaultdict(set)
    for record in records:
        _require(isinstance(record, dict)
                 and set(record) == {'task_entity_id', 'deadline_entity_id', 'deadline_normalized'},
                 f'{context}: invalid task record fields')
        task, deadline, normalized = (record[k] for k in ('task_entity_id', 'deadline_entity_id', 'deadline_normalized'))
        _require(isinstance(task, str) and task in entities and entities[task]['type'] == 'TASK',
                 f'{context}: invalid task reference {task!r}')
        _require(deadline is None or (isinstance(deadline, str) and deadline in entities
                                     and entities[deadline]['type'] == 'DEADLINE'),
                 f'{context}: invalid deadline reference {deadline!r}')
        _require(_valid_norm(normalized) and (deadline is not None or normalized is None),
                 f'{context}: invalid normalized deadline {normalized!r}')
        _require(deadline not in deadlines_by_task[task], f'{context}: duplicate task/deadline pair')
        deadlines_by_task[task].add(deadline)
    for eid, entity in entities.items():
        if entity['type'] == 'TASK':
            links = deadlines_by_task[eid]
            _require(links and (None not in links or len(links) == 1),
                     f'{context}: missing or inconsistent task records for {eid}')


def validate_predictions(inputs: list[dict], predictions: list[dict]) -> None:
    """Raise ValueError on the first contract violation. Inputs may be labeled or label-free."""
    sources = _index(inputs, 'announcement_id', str, 'inputs')
    outputs = _index(predictions, 'announcement_id', str, 'predictions')
    _same_ids(sources, outputs, 'announcements')
    model = None
    for aid, source in sources.items():
        prediction = outputs[aid]
        name = prediction.get('model_name')
        _require(isinstance(name, str) and name in MODEL_NAMES and model in (None, name),
                 f'{aid}: invalid or inconsistent model_name')
        model = name
        _validate_announcement(source, prediction, aid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--predictions', required=True)
    args = parser.parse_args()
    try:
        inputs = read_jsonl(args.inputs)
        validate_predictions(inputs, read_jsonl(args.predictions))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Invalid predictions: {exc}\n')
    print(f'Validated {len(inputs)} predictions.')


if __name__ == '__main__':
    main()
