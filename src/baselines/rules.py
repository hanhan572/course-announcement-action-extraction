"""Interpretable, offset-preserving sentence and entity rules for both baselines."""

import re

from src.data.records import tokenize
from src.postprocessing.link_tasks import (
    DEADLINE_CUE, FORWARD_REFERENCE, GROUP_REFERENCE, REFERENCE_ACTION, REVISION, UNRELATED_CUE, superseded,
)
from src.postprocessing.normalize_dates import TEMPORAL_RE

CLAUSE_BREAK = re.compile(
    r';|(?:,\s*)?\b(?:but|however|whereas)\b|'
    r'(?:,\s*(?:and\s+)?|\s+and\s+)(?=(?:please|kindly|do not|you (?:must|should|need|may|can|do not)|'
    r'if you (?:want|wish|need|are interested)|we (?:will|have)|'
    r'(?:the|this) \w+ (?:is|are|will))\b)', re.I)
CONDITION = re.compile(r'^\s*if\b[^,]+,\s*', re.I)
ENDING = re.compile(r',?\s+(?:so(?: that)?|because|although|though|since|'
                    r'and (?:please note|i\b|we\b|that needs)|'
                    r'(?:from|for) (?:those|students) who|if)\s+', re.I)
TIME_INTRO = re.compile(r'\s+(?:by|on|before|until|no later than|at|through|due(?:\s+on)?|'
                        r'(?:has been |was )?(?:moved|extended|rescheduled) (?:from|to))\s*$', re.I)
TIME_STOP = re.compile(r'\b(?:last|previous|previously|originally|on the day of)\s*$', re.I)
OBLIGATION_WITHOUT_VERB = re.compile(
    r'\b(?:needs? to (?:be|reach|land)|must be|should (?:be|accompany|land|reach)|'
    r'(?:(?:is|are) )?expected|(?:is|are) needed|(?:is|are) being accepted)\b', re.I)
DUE = re.compile(r'\b(?:(?:is|are) )?(?:now )?due\b', re.I)
HEADER = re.compile(r'\b(?:reminder(?: that)?|heads up|check.in|next up|for (?:everyone|all students))\s*[:,]\s*', re.I)
OPTIONAL_OBJECT = re.compile(r'\b(?:optional|extra[- ]credit|recommended)\b', re.I)
LIST_PREFIX = re.compile(r'^[\s>*#▪•–—-]*(?:\d+[.)]\s+)?')
ISOLATED_REFERENCE = re.compile(r'^(?:the )?(?:deadline|cutoff|submission|it|this|everything|both)\b', re.I)


class KeywordRules:
    """Apply obligation, imperative, and exclusion cues at clause scope."""

    def __init__(self, config):
        phrases = set(config['phrases'])
        verbs = phrases | set(config['verbs'].split())
        verb = '|'.join(re.escape(v) for v in sorted(verbs, key=lambda v: (-len(v), v)))
        ip = ''.join(config['imperative_prefix'].splitlines())
        obligation = ''.join(config['obligation_cue'].splitlines())
        self.verb = re.compile(rf'\b(?:{verb})\b', re.I)
        self.coordinated = re.compile(
            rf'(?:,\s*(?:and\s+)?|\s+and\s+)(?P<verb>{verb})\b', re.I)
        self.imperative = re.compile(rf"\A(?:{ip})?(?P<verb>{verb})\b", re.I)
        self.obligation = re.compile(rf"(?:{obligation})(?P<verb>{verb})\b", re.I)
        self.exclusion = re.compile(''.join(config['non_requirement'].splitlines()), re.I)
        self.task_object = re.compile(''.join(config['task_object'].splitlines()), re.I)

    def _first_verb(self, clause):
        first = self.imperative.match(clause) or self.obligation.search(clause)
        if first is None:
            vocative = re.match(r"^[^,:]{1,55}\b(?:students|everyone|folks|class|team),\s*", clause, re.I)
            if vocative and (match := self.imperative.match(clause[vocative.end():])):
                return vocative.end() + match.start('verb')
        if first is None and ':' in clause:
            header, _, body = clause.partition(':')
            match = self.imperative.match(body.lstrip())
            if len(header) <= 80 and match:
                offset = len(clause) - len(body.lstrip())
                return offset + match.start('verb')
        return first.start('verb') if first else None

    def _task_end(self, clause, start, limit):
        chunk = clause[start:limit]
        stop = ENDING.search(chunk)
        end = stop.start() if stop else len(chunk)
        for temporal in TEMPORAL_RE.finditer(chunk, 0, end):
            left = chunk[:temporal.start()]
            cue = TIME_INTRO.search(left)
            revision_intro = re.search(r',?\s+(?:is now|now|originally|previously)\s+due\s*$', chunk[:temporal.start()], re.I)
            if revision_intro:
                end = revision_intro.start()
                break
            if cue:
                end = cue.start()
                break
            if (temporal.start() > 0 and left[-1].isspace()
                    and (not left.rstrip().endswith(('for', 'of', 'about', 'from', 'the'))
                         or temporal.group().lower().startswith(('the end', 'the start')))):
                end = temporal.start()
                break
        return start + len(chunk[:end].rstrip(' \t\r\n.,;:!?–—'))

    def _implicit(self, clause):
        if self.exclusion.search(clause) or ISOLATED_REFERENCE.match(clause):
            return None
        if not self.task_object.search(clause):
            return None
        match = OBLIGATION_WITHOUT_VERB.search(clause)
        if match and self.task_object.search(clause[:match.start()]):
            end = self._task_end(clause, 0, len(clause))
            return 0, end
        due = DUE.search(clause)
        if not due or REVISION.search(clause) or not self.task_object.search(clause[:due.start()]):
            return None
        if not TEMPORAL_RE.match(re.sub(r'^\s*(?:on\s+)?', '', clause[due.end():])):
            return None
        start = re.match(r'(?:your\s+)?', clause, re.I).end()
        end = due.end() if due.group().lower() == 'due' else due.start()
        return start, len(clause[:end].rstrip())

    def _clause_tasks(self, clause):
        if not clause:
            return
        first = self._first_verb(clause)
        if first is None:
            implicit = self._implicit(clause)
            if implicit:
                yield implicit
            return
        if self.exclusion.search(clause[:first]) or re.search(r'\bif you\s*$', clause[:first], re.I):
            return
        actions = [(first, first)]
        for coordinated in self.coordinated.finditer(clause, first):
            start = coordinated.start('verb')
            if not re.search(r'\w', clause[self.verb.match(clause, actions[-1][0]).end():coordinated.start()]):
                continue  # Two verbs can share one object, as in 'scan and upload your notes'.
            if re.match(r'\s+(?:it|them)\b', clause[coordinated.end():], re.I):
                continue
            if ENDING.search(clause, actions[-1][0], coordinated.start()):
                continue
            actions.append((start, coordinated.start()))
        for index, (start, _) in enumerate(actions):
            limit = actions[index + 1][1] if index + 1 < len(actions) else len(clause)
            end = self._task_end(clause, start, limit)
            fragment = clause[start:limit]
            optional_suffix = re.match(r'\s+(?:if you (?:want|wish|like|prefer|need)|at your discretion)\b',
                                       clause[end:limit], re.I)
            if OPTIONAL_OBJECT.search(clause[start:end]) or optional_suffix:
                continue
            if re.search(r'\b(?:cancelled|canceled)\b', fragment, re.I):
                continue
            verb = self.verb.match(clause, start)
            if verb and end > verb.end() and re.search(r'\w', clause[verb.end():end]):
                tail = clause[verb.end():end].strip().lower()
                if not re.match(r'^(?:that\b|the following$|this$|these$|care$)', tail):
                    yield start, end

    def task_spans(self, sentence):
        sentence = sentence.replace('’', "'")
        sections = [(match.start(), match.end()) for match in CLAUSE_BREAK.finditer(sentence)]
        left = 0
        spans = []
        for right, after in [*sections, (len(sentence), len(sentence))]:
            clause = sentence[left:right]
            head = LIST_PREFIX.match(clause).end()
            condition = CONDITION.match(clause[head:])
            if condition and not self.exclusion.search(condition.group()):
                if re.search(r'\b(?:trouble|questions|need (?:help|support))\b', condition.group(), re.I):
                    left = after
                    continue
                head += condition.end()
            header = HEADER.match(clause, head)
            if header:
                head = header.end()
            spans.extend((left + head + a, left + head + b) for a, b in self._clause_tasks(clause[head:]))
            left = after
        return spans

    def predict(self, texts):
        return [int(bool(self.task_spans(text))) for text in texts]


def _deadline_spans(content, local_tasks, allow_reference):
    if not local_tasks and not allow_reference:
        return
    previous_end = None
    for match in TEMPORAL_RE.finditer(content):
        start, end = match.span()
        left = content[:start]
        preceding_barrier = max(left.rfind(';'), left.rfind('!'), left.rfind('?'))
        prefix = left[preceding_barrier + 1:]
        temporal_clause = re.split(r',?\s+\b(?:but|although|whereas|however)\b\s*', prefix, flags=re.I)[-1]
        revision = REVISION.search(content)
        preposition = TIME_INTRO.search(prefix)
        explicit_cue = DEADLINE_CUE.search(temporal_clause) or GROUP_REFERENCE.search(temporal_clause)
        if superseded(content, start, end) or TIME_STOP.search(temporal_clause):
            continue
        if any(start < task_end and end > task_start for task_start, task_end in local_tasks):
            continue
        unrelated = UNRELATED_CUE.search(temporal_clause)
        clause_start = start - len(temporal_clause)
        if unrelated and not revision and not any(clause_start + unrelated.end() < b <= start for _, b in local_tasks):
            continue
        if OPTIONAL_OBJECT.search(temporal_clause) and not any(a >= start - len(temporal_clause) for a, _ in local_tasks):
            continue
        coordinated = (previous_end is not None and re.fullmatch(
            r'\s*(?:,\s*)?(?:and|or|through|to)\s*', content[previous_end:start], re.I))
        if local_tasks:
            earlier = [(a, b) for a, b in local_tasks if preceding_barrier < b <= start]
            if earlier and ENDING.search(content, earlier[-1][1], start):
                continue
            adjacent = any(not re.search(r'\w', content[b:start]) for _, b in local_tasks if b <= start)
            before_task = preposition and re.match(r'\s*,', content[end:]) and any(a >= end for a, _ in local_tasks)
            if not (explicit_cue or adjacent or before_task or revision or coordinated or
                    (preposition and any(preceding_barrier < b <= start for _, b in local_tasks))):
                continue
            if re.search(r'\b(?:available|scheduled|posted|held)\s+(?:on|at|by)\s*$', prefix, re.I) and not revision:
                continue
        elif not (explicit_cue or (preposition and (FORWARD_REFERENCE.search(content) and content.rstrip().endswith(':')
                                                     or REFERENCE_ACTION.search(content)))):
            continue
        previous_end = end
        yield start, end


def extract_entities(text, sentences, labels, rules):
    """Return nonoverlapping, token-aligned predictions with announcement offsets."""
    tokens = tokenize(text)
    starts = {start for _, start, _ in tokens}
    ends = {end for _, _, end in tokens}
    spans = []
    task_positions = [
        rules.task_spans(s['text']) if labels[s['sentence_id']] else [] for s in sentences
    ]
    for index, sentence in enumerate(sentences):
        base = sentence['start']
        content = text[base:sentence['end']]
        tasks = task_positions[index]
        has_nearby_task = any(task_positions[max(0, index - 3):index + 4])
        deadlines = _deadline_spans(content, tasks, has_nearby_task)
        for kind, candidates in (('TASK', tasks), ('DEADLINE', deadlines)):
            for start, end in candidates:
                if base + start in starts and base + end in ends:
                    spans.append((base + start, base + end, sentence['sentence_id'], kind))
    return [
        {'entity_id': f'p{i}', 'sentence_id': sid, 'type': kind,
         'start': start, 'end': end, 'text': text[start:end]}
        for i, (start, end, sid, kind) in enumerate(sorted(spans), 1)
    ]
