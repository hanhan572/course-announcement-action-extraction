from pathlib import Path

import pytest
import yaml

from src.baselines.predict import predict_announcements
from src.baselines.rules import KeywordRules
from src.data.records import split_sentences, to_test_input
from src.evaluation.validate_predictions import validate_predictions
from src.postprocessing import build_task_records, normalize_deadline

POSTED = '2026-12-03T09:00:00-05:00'
ZONE = 'America/New_York'


@pytest.fixture(scope='module')
def rules():
    config = Path(__file__).resolve().parents[2] / 'configs/baselines.yaml'
    return KeywordRules(yaml.safe_load(config.read_text())['keyword_rules'])


@pytest.mark.parametrize(('sentence', 'expected'), [
    ('Please submit Homework 4 by Friday.', ['submit Homework 4']),
    ('Lecture slides are now available.', []),
    ('You may attend the optional review session.', []),
    ('You do not need to submit the worksheet.', []),
    ('Please do not email the TAs your code.', []),
    ("Don't forget to turn in the worksheet.", ['turn in the worksheet']),
    ('Complete the survey.', ['Complete the survey']),
    ('Submit Homework 3 and complete the survey by Monday.', ['Submit Homework 3', 'complete the survey']),
    ('You may skim the article, but please upload your essay by Friday.', ['upload your essay']),
    ('Please upload the essay, and you may attend review.', ['upload the essay']),
    ('Submit the essay and do not email the TA.', ['Submit the essay']),
    ('Submit the essay by Friday so you can get feedback.', ['Submit the essay']),
    ('If you missed the exam, submit the makeup request.', ['submit the makeup request']),
    ('If you want to, submit an optional sketch.', []),
    ('Students who missed the exam must contact the instructor.', ['contact the instructor']),
    ('The instructor will post the slides.', []),
    ('Please note that grades will be available soon.', []),
    ('- Required: finish the worksheet by Friday.', ['finish the worksheet']),
    ('The problem set is due tomorrow.', ['The problem set']),
])
def test_keyword_actions(rules, sentence, expected):
    assert [sentence[start:end] for start, end in rules.task_spans(sentence)] == expected
    assert rules.predict([sentence]) == [int(bool(expected))]


@pytest.mark.parametrize(('expression', 'posted', 'zone', 'expected'), [
    ('Friday', POSTED, ZONE, '2026-12-04'),
    ('Thursday', POSTED, ZONE, '2026-12-10'),
    ('next Thursday', POSTED, ZONE, '2026-12-10'),
    ('tomorrow at noon', POSTED, ZONE, '2026-12-04T12:00:00-05:00'),
    ('11:59 pm tonight', POSTED, ZONE, '2026-12-03T23:59:00-05:00'),
    ('tonight', POSTED, ZONE, None),
    ('in two days', POSTED, ZONE, '2026-12-05'),
    ('Tuesday, December 8', POSTED, ZONE, '2026-12-08'),
    ('Monday, December 8', POSTED, ZONE, None),
    ('January 9', POSTED, ZONE, '2027-01-09'),
    ('July 4', POSTED, ZONE, None),
    ('January 9', None, ZONE, None),
    ('December 8, 2026', None, None, '2026-12-08'),
    ('Dec. 8th at 9 a.m.', POSTED, ZONE, '2026-12-08T09:00:00-05:00'),
    ('2026-12-08T16:30Z', None, None, '2026-12-08T16:30:00+00:00'),
    ('17:09 on December 8, 2026', None, None, '2026-12-08T17:09:00'),
    ('5:00 pm', POSTED, ZONE, None),
    ('sometime next week', POSTED, ZONE, None),
    ('February 30, 2027', POSTED, ZONE, None),
    ('today', '2026-12-04T01:00:00Z', ZONE, '2026-12-03'),
    ('March 9, 2026 at 5 pm', None, ZONE, '2026-03-09T17:00:00-04:00'),
    ('March 8, 2026 at 2:30 am', None, ZONE, None),
    ('November 1, 2026 at 1:30 am', None, ZONE, None),
    ('December 8, 2026 at 5 pm PST', POSTED, ZONE, '2026-12-08T17:00:00-08:00'),
    ('5 pm UTC on December 8, 2026', POSTED, ZONE, '2026-12-08T17:00:00+00:00'),
])
def test_date_normalization(expression, posted, zone, expected):
    assert normalize_deadline(expression, posted, zone) == expected


def input_record(text):
    return to_test_input({
        'announcement_id': 'toy', 'source': 'synthetic', 'group_id': 'toy_group', 'text': text,
        'posted_at': POSTED, 'timezone': ZONE, 'sentences': split_sentences(text),
    })


@pytest.mark.parametrize(('text', 'expected'), [
    ('Submit Homework 3 and complete the survey by Monday.',
     [('Submit Homework 3', 'Monday'), ('complete the survey', 'Monday')]),
    ('Submit Homework 3 by Monday and complete the survey by Friday.',
     [('Submit Homework 3', 'Monday'), ('complete the survey', 'Friday')]),
    ('Submit the form by Monday and Friday.',
     [('Submit the form', 'Monday'), ('Submit the form', 'Friday')]),
    ('Please finish the quiz. It is due tomorrow.', [('finish the quiz', 'tomorrow')]),
    ('Please finish the quiz by Friday. The quiz is now due Monday.',
     [('finish the quiz', 'Monday')]),
    ('Submit the essay, now due Monday instead of Friday.', [('Submit the essay', 'Monday')]),
    ('Submit the form by Thursday so you can enter the lab on Friday.', [('Submit the form', 'Thursday')]),
    ('Submit the essay sometime next week.', [('Submit the essay', 'sometime next week')]),
    ('Complete the survey. The optional seminar is on Monday.', [('Complete the survey', None)]),
    ('Complete the survey. The guest lecture is on Monday.', [('Complete the survey', None)]),
    ('The deadline is Friday.\nSubmit the essay.', [('Submit the essay', 'Friday')]),
    ('Class tasks, all due Friday:\nSubmit the essay.\nFinish the quiz.',
     [('Submit the essay', 'Friday'), ('Finish the quiz', 'Friday')]),
])
def test_classical_pipeline_preserves_exact_spans_and_links(rules, text, expected):
    source = input_record(text)
    [prediction] = predict_announcements([source], 'keyword_rule', rules)
    validate_predictions([source], [prediction])
    entities = {e['entity_id']: e['text'] for e in prediction['entities']}
    actual = [(entities[r['task_entity_id']], entities.get(r['deadline_entity_id']))
              for r in prediction['task_records']]
    assert actual == expected


def test_shared_linker_does_not_need_classification_labels():
    text = 'Finish the quiz.\nIt was due Friday but is now due Monday.'
    row = input_record(text)
    entities = []
    for id_, kind, content, sid in [('task', 'TASK', 'Finish the quiz', 0),
                                    ('old', 'DEADLINE', 'Friday', 1),
                                    ('new', 'DEADLINE', 'Monday', 1)]:
        start = text.index(content)
        entities.append({'entity_id': id_, 'sentence_id': sid, 'type': kind, 'text': content,
                         'start': start, 'end': start + len(content)})
    assert build_task_records(text, row['sentences'], entities, POSTED, ZONE) == [
        {'task_entity_id': 'task', 'deadline_entity_id': 'new', 'deadline_normalized': '2026-12-07'},
    ]
