"""Local Streamlit demo:  streamlit run src/pipeline/demo_app.py

Uses only the frozen local models. Use invented or course-approved examples; do not deploy publicly with
authentic course announcements.
"""

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.pipeline.system import MODEL_NAMES, AnnouncementSystem, todo_items  # noqa: E402

EXAMPLES = {
    'Multiple tasks + informational': (
        'Hi everyone! Lecture slides for Week 12 are now on the course page. Please submit Homework 4 by '
        'December 8 at 11:59 PM. Also complete the course survey by December 9. The review session on '
        'Thursday is optional.'),
    'Relative and cross-sentence deadline': (
        'Please finish the reading quiz on Chapter 6. It is due tomorrow. Office hours are moved to Friday.'),
    'Missing and ambiguous deadlines': (
        'Remember to sign up for a presentation slot. Upload your project proposal sometime next week. '
        'You do not need to submit the practice worksheet.'),
}
COLORS = {'TASK': '#cfe3ff', 'DEADLINE': '#ffe0b3'}


@st.cache_resource
def system():
    return AnnouncementSystem()


def highlight(text, entities):
    out, pos = [], 0
    for e in sorted(entities, key=lambda e: e['start']):
        out.append(html.escape(text[pos:e['start']]))
        out.append(f'<span style="background:{COLORS[e["type"]]};padding:1px 3px;border-radius:3px" '
                   f'title="{e["type"]}">{html.escape(e["text"])}<sub> {e["type"]}</sub></span>')
        pos = e['end']
    out.append(html.escape(text[pos:]))
    return ''.join(out)


st.set_page_config(page_title='Course Announcement Action Extraction', layout='wide')
st.title('Course Announcement → To-do List')
st.caption('IDS703 final project. Frozen local models only; no LLM is called.')

left, right = st.columns([3, 2])
with right:
    model = st.selectbox('Model', MODEL_NAMES, index=MODEL_NAMES.index('bilstm'))
    example = st.selectbox('Example (invented)', ['(custom)', *EXAMPLES])
    posted_at = st.text_input('Posted at (ISO 8601, optional)', '2026-12-03T09:00:00-05:00')
    tz = st.text_input('Timezone (IANA, optional)', 'America/New_York')
with left:
    default = EXAMPLES.get(example, EXAMPLES['Multiple tasks + informational'])
    text = st.text_area('Announcement text', default, height=180)

if st.button('Extract', type='primary') and text.strip():
    record, pred = system().predict_text(text, model, posted_at.strip() or None, tz.strip() or None)
    st.subheader('Structured to-do list')
    items = todo_items(pred)
    if items:
        st.table([{'Task': i['task'], 'Deadline text': i['deadline_text'] or '—',
                   'Normalized deadline': i['deadline_normalized'] or '—', 'Status': i['status']} for i in items])
    else:
        st.info('No required tasks were found.')
    st.subheader('Extracted spans')
    st.markdown(highlight(text, pred['entities']), unsafe_allow_html=True)
    st.subheader('Sentence classification')
    st.table([{'Sentence': s['text'], 'Actionable': '✔' if p['predicted_actionable'] else '',
               'P(actionable)': f"{p['action_probability']:.2f}" if 'action_probability' in p else '—'}
              for s, p in zip(record['sentences'], pred['sentences'])])
    st.caption('Demo text is split with the Stage 1 sentence splitter; benchmark scores use supplied boundaries.')
