"""Run either classical classifier through the same extraction and linking stack."""

from src.postprocessing import build_task_records

from .rules import extract_entities


def predict_announcements(inputs, model_name, rules, pipeline=None, threshold=None):
    """Consume only sentence text, boundaries, and posting context."""
    texts = [s['text'] for row in inputs for s in row['sentences']]
    probabilities = None
    if model_name == 'keyword_rule':
        actions = rules.predict(texts)
    elif model_name == 'tfidf_logreg':
        probabilities = pipeline.predict_proba(texts)[:, 1] if texts else []
        actions = [int(probability >= threshold) for probability in probabilities]
    else:
        raise ValueError(f'Unknown baseline: {model_name}')

    outputs = []
    idx = 0
    for row in inputs:
        predictions = []
        labels = {}
        for sentence in row['sentences']:
            sid = sentence['sentence_id']
            prediction = {'sentence_id': sid, 'predicted_actionable': actions[idx]}
            if probabilities is not None:
                prediction['action_probability'] = float(probabilities[idx])
            predictions.append(prediction)
            labels[sid] = actions[idx]
            idx += 1
        entities = extract_entities(row['text'], row['sentences'], labels, rules)
        records = build_task_records(row['text'], row['sentences'], entities, row['posted_at'], row['timezone'])
        linked = {record['deadline_entity_id'] for record in records}
        entities = [e for e in entities if e['type'] == 'TASK' or e['entity_id'] in linked]
        outputs.append({'announcement_id': row['announcement_id'], 'model_name': model_name,
                        'sentences': predictions, 'entities': entities, 'task_records': records})
    return outputs
