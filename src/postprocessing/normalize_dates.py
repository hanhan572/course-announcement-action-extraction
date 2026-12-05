"""Recognize deadline expressions and normalize them against posting metadata."""

import re
from datetime import date, datetime, time, timedelta, timezone as fixed_timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MONTHS = dict(zip('january february march april may june july august september october november december'.split(),
                  range(1, 13)))
MONTHS.update({name[:3]: i for name, i in MONTHS.copy().items()})
MONTHS['sept'] = 9
WEEKDAYS = {name: i for i, name in enumerate('monday tuesday wednesday thursday friday saturday sunday'.split())}
WEEKDAYS.update({name[:3]: i for name, i in WEEKDAYS.copy().items()})
MONTH = '(?:' + '|'.join(sorted(MONTHS, key=len, reverse=True)) + r')\.?'
WEEKDAY = '(?:' + '|'.join(name if len(name) > 3 else name + r'\.?'
                         for name in sorted(WEEKDAYS, key=len, reverse=True)) + ')'
DAY = r'\d{1,2}(?:st|nd|rd|th)?'
YEAR = r'(?:,\s*|\s+)\d{4}\b'
NUMBER_WORDS = dict(zip('one two three four five six seven eight nine ten eleven twelve'.split(), range(1, 13)))
AMOUNT = r'(?:\d{1,3}|' + '|'.join(NUMBER_WORDS) + ')'
MONTH_DATE = rf'(?:{MONTH}\s+{DAY}|{DAY}\s+{MONTH})(?:{YEAR})?'
NUMERIC_DATE = r'(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{4})?(?![/\d]))'
DATE = rf'(?:(?:{WEEKDAY},?\s+)?(?:{MONTH_DATE}|{NUMERIC_DATE})|(?:this\s+|next\s+)?{WEEKDAY}|today|tomorrow|tonight|in\s+{AMOUNT}\s+(?:days?|weeks?))'
CLOCK = r'(?:noon|midnight|(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*[ap](?:m|\.m\.?))?|(?:0?[1-9]|1[0-2])\s*[ap](?:m|\.m\.?))'
US_ZONE = {'est': -5, 'edt': -4, 'cst': -6, 'cdt': -5, 'mst': -7, 'mdt': -6, 'pst': -8, 'pdt': -7}
OFFSET = r'(?:z|(?:utc|gmt)(?:[+-]\d{2}:?\d{2})?|[+-]\d{2}:?\d{2}|[ecmp][sd]t)'
TIMED = rf'(?:{DATE}(?:[tT](?=\d)|\s+(?:at\s+)?){CLOCK}(?:\s*{OFFSET})?|{CLOCK}(?:\s*{OFFSET})?\s+(?:on\s+)?{DATE})'
VAGUE = (
    r'as soon as possible|asap|soon|when(?:ever)? (?:you (?:get|have) (?:a|the) chance|it suits you)(?: this month)?'
    r'|(?:sometime )?(?:early|later|late) (?:this|next) (?:week|month)'
    r'|(?:sometime |some point )?(?:this|next) (?:weekend|week|month)'
    r'|(?:sometime |some point |shortly )(?:before|after) (?:the )?[\w-]+(?: [\w-]+){0,3}'
    r'|(?:in|over) the (?:coming|next (?:few|couple of)) (?:days|weeks)'
    r'|in the near future|(?:the )?end of (?:today|day|(?:this|next) (?:week|month))'
    r'|(?:around )?the (?:middle|beginning) of (?:this|next) (?:week|month)'
    r'|in (?:a few|a couple of|several) (?:days|weeks)|later this semester|sometime(?: soon)?\b|(?<=by )then'
    r'|(?:the )?(?:start|end) of (?:the )?(?:class|lecture|lab|section)|before class'
)
TEMPORAL_RE = re.compile(rf'(?<!\w)(?:{TIMED}|{VAGUE}|{DATE}|{CLOCK}(?:\s*{OFFSET})?)(?!\w)', re.I)
DAY_CLOCK_RE = re.compile(rf'(?P<day>{DATE})(?:t(?=\d)|\s+(?:at\s+)?)(?P<clock>{CLOCK})(?:\s*(?P<offset>{OFFSET}))?', re.I)
CLOCK_DAY_RE = re.compile(rf'(?P<clock>{CLOCK})(?:\s*(?P<offset>{OFFSET}))?\s+(?:on\s+)?(?P<day>{DATE})', re.I)
MONTH_FIRST_RE = re.compile(rf'(?P<month>{MONTH})\s+(?P<day>{DAY})(?P<year>{YEAR})?', re.I)
DAY_FIRST_RE = re.compile(rf'(?P<day>{DAY})\s+(?P<month>{MONTH})(?P<year>{YEAR})?', re.I)
WEEKDAY_PREFIX_RE = re.compile(rf'(?P<weekday>{WEEKDAY}),?\s+(?P<date>{MONTH_DATE}|{NUMERIC_DATE})', re.I)
RELATIVE_RE = re.compile(rf'in\s+({AMOUNT})\s+(days?|weeks?)', re.I)
TIME_RE = re.compile(r'(\d{1,2})(?::(\d{2})(?::(\d{2}))?)?\s*(am|pm)?')
MISSING_YEAR_HORIZON_DAYS = 183


def _posting(posted_at, zone):
    if not posted_at:
        return None
    posted = datetime.fromisoformat(posted_at)
    if posted.tzinfo is None:
        return None
    return posted.astimezone(zone) if zone else posted


def _calendar_day(year, month, day, reference):
    if year:
        return date(year, month, day)
    if reference is None:
        return None
    for candidate_year in (reference.year, reference.year + 1):
        try:
            candidate = date(candidate_year, month, day)
        except ValueError:
            continue
        if 0 <= (candidate - reference).days <= MISSING_YEAR_HORIZON_DAYS:
            return candidate
    return None


def _date(part, reference, has_clock):
    if part in {'today', 'tomorrow', 'tonight'}:
        if reference is None or (part == 'tonight' and not has_clock):
            return None
        return reference + timedelta(days=part == 'tomorrow')
    relative = RELATIVE_RE.fullmatch(part)
    if relative and reference:
        amount, unit = relative.groups()
        days = int(amount) if amount.isdecimal() else NUMBER_WORDS[amount]
        return reference + timedelta(days=days * (7 if unit.startswith('week') else 1))
    weekday = re.sub(r'^(?:this|next)\s+', '', part).rstrip('.')
    if weekday in WEEKDAYS:
        return (reference + timedelta(days=(WEEKDAYS[weekday] - reference.weekday()) % 7 or 7)
                if reference else None)

    prefixed = WEEKDAY_PREFIX_RE.fullmatch(part)
    if prefixed:
        part = prefixed['date']
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', part):
        resolved = date.fromisoformat(part)
    elif re.fullmatch(r'\d{1,2}/\d{1,2}(?:/\d{4})?', part):
        month, day, *year = map(int, part.split('/'))
        resolved = _calendar_day(year[0] if year else None, month, day, reference)
    else:
        named = MONTH_FIRST_RE.fullmatch(part) or DAY_FIRST_RE.fullmatch(part)
        if named is None:
            return None
        month = MONTHS[named['month'].rstrip('.')]
        day = int(re.match(r'\d+', named['day']).group())
        year = int(named['year'].lstrip(', ')) if named['year'] else None
        resolved = _calendar_day(year, month, day, reference)
    if prefixed and resolved and resolved.weekday() != WEEKDAYS[prefixed['weekday'].rstrip('.')]:
        return None
    return resolved


def _clock(part):
    part = part.replace('.', '')
    if part in {'noon', 'midnight'}:
        return time(12 if part == 'noon' else 0)
    hour, minute, second, meridiem = TIME_RE.fullmatch(part).groups()
    hour = int(hour)
    if meridiem:
        if not 1 <= hour <= 12:
            raise ValueError('Invalid 12-hour clock')
        hour = hour % 12 + (12 if meridiem == 'pm' else 0)
    return time(hour, int(minute or 0), int(second or 0))


def _explicit_offset(part):
    if part in US_ZONE:
        return fixed_timezone(timedelta(hours=US_ZONE[part]))
    part = re.sub(r'^(utc|gmt)', '', part)
    if part in {'z', ''}:
        return fixed_timezone.utc
    hours, minutes = int(part[1:3]), int(part[-2:])
    if hours > 23 or minutes > 59:
        raise ValueError('Invalid UTC offset')
    offset = timedelta(hours=hours, minutes=minutes)
    return fixed_timezone(-offset if part.startswith('-') else offset)


def normalize_deadline(expression: str, posted_at: str | None, timezone: str | None) -> str | None:
    """Return an ISO date/datetime when the deadline has sufficient context."""
    try:
        zone = ZoneInfo(timezone) if timezone else None
    except (ZoneInfoNotFoundError, ValueError):
        zone = None
    try:
        posted = _posting(posted_at, zone)
        reference = posted.date() if posted else None
        expression = re.sub(r'\s+', ' ', expression.strip().lower()).rstrip('!?')
        timed = DAY_CLOCK_RE.fullmatch(expression) or CLOCK_DAY_RE.fullmatch(expression)
        day = _date(timed['day'] if timed else expression, reference, timed is not None)
        if day is None:
            return None
        if timed is None:
            return day.isoformat()
        offset = (_explicit_offset(timed['offset']) if timed['offset']
                  else zone or (posted.tzinfo if posted else None))
        stamp = datetime.combine(day, _clock(timed['clock']), tzinfo=offset)
        if isinstance(offset, ZoneInfo) and stamp.utcoffset() != stamp.replace(fold=1).utcoffset():
            return None  # A DST transition makes this wall time ambiguous or nonexistent.
        return stamp.isoformat(timespec='seconds')
    except (ValueError, OverflowError):
        return None
