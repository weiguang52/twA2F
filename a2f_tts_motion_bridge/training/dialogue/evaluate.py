"""Loopback T2F audit. Only run against a trusted local service (pickle NPY)."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random

import grpc
from ..rewrite.rpc_benchmark import request, latency, read_cases, rpc
from ..rewrite.make_pairs import HERE as OLD
from ...motion_core.fast_face_prompt import parse_fast_face

HERE = Path(__file__).parent
# These were explicit rejects before the robot gained the two new presets.
CHANGED = {'给我做个鬼脸再闭眼': '鬼脸然后闭眼', '嘴角往下压': '撇嘴'}
HISTORICAL = ['development', 'acceptance', 'challenge', 'extra_checks', 'holdout', 'transfer']


def suites():
    for name in ('field', 'transfer', 'independent', 'semantics', 'spoken', 'external', 'natural', 'context'):
        for text, gold in read_cases(HERE / (name + '.tsv')):
            if gold.startswith('~'):
                yield name, 'strict', text, '-', False
                yield name, 'approximate', text, gold[1:], True
            elif gold == '-':
                yield name, 'reject', text, gold, False
                yield name, 'reject_opt_in', text, gold, True
            else:
                yield name, 'exact', text, gold, False
    seen = {}
    for name in HISTORICAL:
        for text, gold in read_cases(OLD / (name + '.tsv')):
            if text in seen and seen[text] != gold:
                raise ValueError('Contradictory legacy reference')
            seen[text] = gold
    assert len(seen) == 597
    for text, gold in seen.items():
        if text in CHANGED:
            assert gold == '-'
            yield 'legacy', 'expanded', text, CHANGED[text], False
        else:
            yield 'legacy', 'reject' if gold == '-' else 'exact', text, gold, False
    for y in dict.fromkeys(g for g in seen.values() if g != '-'):
        yield 'direct', 'exact', y, y, False


def stats(rows):
    return dict(
        n=len(rows),
        ok=sum(r['ok'] for r in rows),
        routes=dict(Counter(r['source'] for r in rows)),
        total_ms=latency([r['total_ms'] for r in rows]),
        first_ms=latency([r['first_ms'] for r in rows]),
    )


def evaluate(args):
    cases = list(suites())
    if args.repeats < 1:
        raise ValueError('Expected at least one repeat')
    for group, kind, text, gold, approx in cases:
        if gold != '-' and not parse_fast_face(gold):
            raise ValueError('Invalid reference ' + gold)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    rng = random.Random(138)
    with grpc.insecure_channel(f'127.0.0.1:{args.port}') as channel:
        grpc.channel_ready_future(channel).result(timeout=25)
        stub = rpc.VoiceAgentStub(channel)
        request(stub, '给我笑一个', '微笑', 0, args.output, False)
        for repeat in range(args.repeats):
            ordered = list(enumerate(cases, 1))
            rng.shuffle(ordered)
            for i, (group, kind, text, gold, approx) in ordered:
                row = request(
                    stub,
                    text,
                    gold,
                    i,
                    args.output,
                    repeat == 0 and (args.save or group == 'field'),
                    allow_approximation=approx,
                )
                if row['source'] != 'reject':
                    proxy = kind == 'approximate'
                    row['ok'] &= row['match'] == ('approximate' if proxy else 'exact') and row['omitted'] == (
                        ['cheek_puff'] if proxy else []
                    )
                if group == 'direct':
                    row['ok'] &= row['source'] == 'fast_grammar'
                row.update(i=i, repeat=repeat, group=group, kind=kind)
                records.append(row)
                if not row['ok']:
                    print('FAIL', group, kind, text, gold, row.get('standard', row.get('error')), flush=True)
    groups = sorted(set((r['group'], r['kind']) for r in records))
    summary = {
        g + '/' + k: stats([r for r in records if (r['group'], r['kind']) == (g, k)]) for g, k in groups
    }
    routes = {
        src: stats([r for r in records if r['source'] == src])
        for src in sorted(set(r['source'] for r in records))
    }
    errors = [(r['text'], r['gold'], r.get('standard', r.get('error'))) for r in records if not r['ok']]
    passed = not errors and all(
        s['total_ms']['p95'] <= (30 if name == 'fast_grammar' else 1000) for name, s in routes.items()
    )
    report = dict(
        groups=summary,
        routes=routes,
        changed=CHANGED,
        repeats=args.repeats,
        passed=passed,
        errors=errors,
        sha256={
            x: hashlib.sha256((HERE / (x + '.tsv')).read_bytes()).hexdigest()
            for x in (
                'field',
                'transfer',
                'independent',
                'semantics',
                'spoken',
                'external',
                'natural',
                'context',
            )
        },
    )
    for k, v in {**summary, **routes}.items():
        print(k, v['ok'], v['n'], round(v['total_ms']['p95'], 2), v['routes'])
    for name, obj in [('records', records), ('report', report)]:
        (args.output / (name + '.json')).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8'
        )
    if not passed:
        raise SystemExit('Failed regression checks, see report.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=50068)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--save', action='store_true')
    evaluate(p.parse_args())
