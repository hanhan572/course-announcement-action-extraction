"""Command-line inference with any frozen model (no GUI, no LLM calls).

Single announcement:
    python -m src.pipeline.cli --model bilstm --posted-at 2026-12-03T09:00:00-05:00 \
        --timezone America/New_York --text "Please submit Homework 4 by Friday. Slides are posted."

Batch over a label-free JSONL file (supplied sentence boundaries are used):
    python -m src.pipeline.cli --model bilstm --inputs data/processed/test_inputs.jsonl --output preds.jsonl
"""

import argparse
import json
import sys

from src.data.records import read_jsonl, write_jsonl
from src.evaluation.validate_predictions import validate_predictions

from .system import MODEL_NAMES, AnnouncementSystem, todo_items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=MODEL_NAMES, default='bilstm')
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--text')
    src.add_argument('--inputs')
    parser.add_argument('--posted-at')
    parser.add_argument('--timezone')
    parser.add_argument('--output')
    parser.add_argument('--json', action='store_true', help='Print the raw contract prediction')
    args = parser.parse_args(argv)
    system = AnnouncementSystem()
    if args.inputs:
        inputs = read_jsonl(args.inputs)
        preds = system.predict(inputs, args.model)
        validate_predictions(inputs, preds)
        if not args.output:
            parser.error('--output is required with --inputs')
        write_jsonl(args.output, preds)
        print(f'Wrote {len(preds)} validated {args.model} predictions to {args.output}')
        return
    record, pred = system.predict_text(args.text, args.model, args.posted_at, args.timezone)
    if args.json:
        json.dump(pred, sys.stdout, indent=2, ensure_ascii=False)
        print()
        return
    print(f'Model: {args.model}')
    print('Sentences:')
    for s, p in zip(record['sentences'], pred['sentences']):
        mark = 'ACTION' if p['predicted_actionable'] else '  info'
        print(f'  [{mark}] {s["text"]}')
    items = todo_items(pred)
    print('To-do list:' if items else 'To-do list: (no required tasks found)')
    for item in items:
        due = item['deadline_normalized'] or (f'"{item["deadline_text"]}" (unresolved)'
                                              if item['deadline_text'] else 'no deadline')
        print(f'  - {item["task"]}  ->  {due}')


if __name__ == '__main__':
    main()
