"""Run one LoRA adapter against the same frozen semantic contrast set."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ...motion_core.face_rewrite import FaceRewriter, resolve_prompt
from ...motion_core.fast_face_prompt import parse_fast_face
from ..rewrite.make_pairs import read_cases


def compare(model, train):
    rows = []
    for text, gold in read_cases(Path(__file__).with_name('semantics.tsv')):
        if text in train:
            raise ValueError('Verbatim overlap with training inputs')
        expected = None if gold == '-' else parse_fast_face(gold)
        if gold != '-' and expected is None:
            raise ValueError('Invalid gold plan')
        try:
            result = resolve_prompt(text, rewriter=model)
        except ValueError as exc:
            source, output, ok = 'reject', str(exc), expected is None
        else:
            source, output, ok = result.source, result.standard, result.plan == expected
        rows.append(dict(text=text, gold=gold, source=source, output=output, ok=ok))
    summary = {}
    for name, reject in [('positive', False), ('negative', True)]:
        group = [r for r in rows if (r['gold'] == '-') == reject]
        summary[name] = dict(
            n=len(group), ok=sum(r['ok'] for r in group), routes=dict(Counter(r['source'] for r in group))
        )
    return {'summary': summary, 'records': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--train', type=Path, required=True, help='Training inputs to check against the test set'
    )
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(FaceRewriter(args.base, args.adapter, args.device), dict(read_cases(args.train)))
    with args.output.open('x', encoding='utf-8') as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
