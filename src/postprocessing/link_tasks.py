"""Link supplied TASK and DEADLINE spans without consulting sentence labels."""

import re
from collections import defaultdict

from src.data.records import tokenize

from .normalize_dates import normalize_deadline

DEADLINE_CUE = re.compile(
    r"\b(?:due|deadline|cutoff|(?:submission|turn-in)\s+(?:is|closes?)|"
    r"closes?|locks?|need(?:s)? to be (?:in|done|submitted)|(?:window|registration)\s+ends?|"
    r"new\s+(?:date|due date)|(?:moved|extended|rescheduled)\s+to)\b", re.I)
REVISION = re.compile(r'\b(?:now due|new (?:due date|deadline)|(?:moved|extended|rescheduled) (?:from|to)|'
                      r'(?:originally|previously|was) due|instead of|rather than|no longer due)\b', re.I)
OLD_DATE_PREFIX = re.compile(r'\b(?:originally|previously|was|no longer) (?:due|scheduled)\b|'
                             r'\b(?:instead of|rather than|not|(?:moved|extended|rescheduled) from)\s*$', re.I)
NEW_DATE_PREFIX = re.compile(r'\b(?:now (?:due|on|at)|new (?:date|due date|deadline)|'
                             r'(?:moved|extended|rescheduled) to|from\b.+\bto)\b', re.I)
GROUP_REFERENCE = re.compile(r'\b(?:all (?:of these|of them|(?:\w+ )?items|due)|everything|both)\b', re.I)
FORWARD_REFERENCE = re.compile(r'\b(?:following|list|everything|both|all due|all tasks)\b', re.I)
NON_REQUIREMENT = re.compile(r'\b(?:optional|extra.credit|cancel(?:led|ed)|not required|need not|no longer due)\b', re.I)
REFERENCE_ACTION = re.compile(r'\b(?:do (?:that|it|them)|(?:has|needs) to happen|need (?:those|these|it|them))\b', re.I)
GENERIC_REFERENCE = re.compile(r'\b(?:it|this|that|these|both|everything|your deadline|the deadline|'
                               r'the cutoff|(?:final )?submission(?:s)?|turn-in|the window)\b', re.I)
UNRELATED_CUE = re.compile(r'\b(?:guest lecture|office hours|review session|seminar|workshop|'
                           r'grades? (?:are|will be) (?:released|posted)|posted on|took place|'
                           r'happened|was held|last week)\b', re.I)
STOPWORDS = set(("a an the and to in on my me your our their it its this that we all "
                 "by before for due need should must be please now is was originally "
                 "deadline cutoff date submission submit finish complete turn upload send "
                 "new extended moved from instead rather than").split())


def superseded(sentence, start, end):
    """Identify an old temporal mention from its local revision cues."""
    before, after = sentence[:start], sentence[end:]
    old = list(OLD_DATE_PREFIX.finditer(before))
    new = list(NEW_DATE_PREFIX.finditer(before))
    if old and (not new or old[-1].start() > new[-1].start()):
        return True
    if re.match(r'\s*(?:[;,]\s*)?(?:but\s+(?:is\s+)?now|(?:and\s+)?(?:has been\s+)?(?:moved|extended|rescheduled)\s+to)\b',
                after, re.I):
        return True
    return bool(re.search(r'\bfrom\s*$', before, re.I) and re.match(r'\s+to\b', after, re.I)
                and REVISION.search(sentence))


def _words(text):
    return {token.lower() for token, _, _ in tokenize(text)
            if len(token) > 2 and token.isalpha()} - STOPWORDS


def _local_links(text, tasks, deadlines, sentence_start):
    assigned = set()
    previous_linked = []
    for idx, deadline in enumerate(deadlines):
        preceding = [task for task in tasks if task['end'] <= deadline['start']]
        available = [task for task in preceding if task['entity_id'] not in assigned]
        start = sentence_start if idx == 0 else deadlines[idx - 1]['end']
        continuation = text[start:deadline['start']]
        alternative = idx > 0 and re.fullmatch(r'\s*(?:,\s*)?(?:and|or|through|to)?\s*', continuation, re.I) is not None
        if available:
            linked = available
            for position, (left, right) in enumerate(zip(available, available[1:])):
                if re.search(r';|[.!?]|\b(?:but|whereas)\b', text[left['end']:right['start']], re.I):
                    linked = available[position + 1:]
        elif alternative and preceding:
            linked = previous_linked
        elif not preceding:
            next_due = deadlines[idx + 1]['start'] if idx + 1 < len(deadlines) else len(text)
            linked = [task for task in tasks if task['start'] >= deadline['end'] and task['end'] <= next_due]
        else:
            linked = []
        assigned.update(task['entity_id'] for task in linked)
        previous_linked = linked
        yield deadline, linked


def _cross_tasks(sentence_text, deadline, before, after, links):
    prior = [task for task in before if task['end'] <= deadline['start']]
    if NON_REQUIREMENT.search(sentence_text) or UNRELATED_CUE.search(sentence_text):
        return []
    context = _words(sentence_text.replace(deadline['text'], ''))
    scored = [(len(context & _words(task['text'])), task) for task in [*prior, *after]]
    best = max((score for score, _ in scored), default=0)
    if GROUP_REFERENCE.search(sentence_text):
        if FORWARD_REFERENCE.search(sentence_text) and sentence_text.rstrip().endswith(':'):
            return [task for task in after if not links[task['entity_id']]]
        if prior:
            candidates = prior[-2:] if re.search(r'\bboth\b', sentence_text, re.I) else prior
            return candidates
    if best:
        nearest = min((task for score, task in scored if score == best),
                      key=lambda task: abs(task['start'] - deadline['start']))
        return [nearest]
    if FORWARD_REFERENCE.search(sentence_text) and sentence_text.rstrip().endswith(':'):
        return [task for task in after if not links[task['entity_id']]]
    if prior and (GENERIC_REFERENCE.search(sentence_text) or DEADLINE_CUE.search(sentence_text) or REFERENCE_ACTION.search(sentence_text)):
        last_sentence = prior[-1]['sentence_id']
        return [task for task in prior if task['sentence_id'] == last_sentence]
    if not prior and GENERIC_REFERENCE.search(sentence_text):
        return after[:1]
    return []


def build_task_records(
    text: str, sentences: list[dict], entities: list[dict], posted_at: str | None,
    timezone: str | None,
) -> list[dict]:
    """Associate predicted spans using local coordination and nearby references."""
    ordered = sorted(sentences, key=lambda s: s['start'])
    by_sentence = defaultdict(list)
    links = defaultdict(list)
    tasks = []
    for entity in sorted(entities, key=lambda e: e['start']):
        by_sentence[entity['sentence_id']].append(entity)
        if entity['type'] == 'TASK':
            tasks.append(entity)
    deferred = []
    for idx, sentence in enumerate(ordered):
        start = sentence['start']
        content = text[start:sentence['end']]
        spans = by_sentence[sentence['sentence_id']]
        local_tasks = [e for e in spans if e['type'] == 'TASK']
        deadlines = [e for e in spans if e['type'] == 'DEADLINE'
                     and not superseded(content, e['start'] - start, e['end'] - start)]
        if not local_tasks:
            deferred.extend((idx, content, e) for e in deadlines)
        for deadline, matching in _local_links(text, local_tasks, deadlines, start):
            for task in matching:
                links[task['entity_id']].append(deadline)
    for idx, content, deadline in deferred:
        if not (DEADLINE_CUE.search(content) or GROUP_REFERENCE.search(content)
                or FORWARD_REFERENCE.search(content) or REFERENCE_ACTION.search(content)):
            continue
        prior = {s['sentence_id'] for s in ordered[max(0, idx - 3):idx]}
        following = {s['sentence_id'] for s in ordered[idx + 1:idx + 4]}
        matched = _cross_tasks(content, deadline, [t for t in tasks if t['sentence_id'] in prior],
                               [t for t in tasks if t['sentence_id'] in following], links)
        for task in matched:
            existing = links[task['entity_id']]
            if REVISION.search(content):
                existing[:] = [deadline]
            elif not existing or all(d['sentence_id'] == deadline['sentence_id'] for d in existing):
                existing.append(deadline)
    return [
        {'task_entity_id': task['entity_id'],
         'deadline_entity_id': deadline['entity_id'] if deadline else None,
         'deadline_normalized': normalize_deadline(deadline['text'], posted_at, timezone) if deadline else None}
        for task in tasks for deadline in (links[task['entity_id']] or [None])
    ]
