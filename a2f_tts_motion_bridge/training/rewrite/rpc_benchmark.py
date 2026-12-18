"""Measure loopback RPC through final segment receipt and audit all 13 DOFs."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import random
import time

import grpc
import numpy as np

from .evaluate import audit, latency
from .make_pairs import HERE, read_cases
from ...entrypoints.prompt_face_server import pb, rpc
from ...motion_core.fast_face_prompt import parse_fast_face
from ...motion_core.prompt_region import RegionFaceTrack


def request(stub, text, gold, i, directory, first, *, allow_approximation=False):
    req = pb.AudioRequest(
        request_id=f'audit-{i}',
        end_of_stream=True,
        meta={'prompt': text, 'region': 'all', 'export_fps': '90', 'segment_ms': '640'},
    )
    if allow_approximation:
        req.meta['allow_approximation'] = 'true'
    start = time.perf_counter_ns()
    replies = []
    first_ms = None
    for r in stub.StreamSession(iter([req]), timeout=12):
        if first_ms is None:
            first_ms = (time.perf_counter_ns() - start) / 1e6
        replies.append(r)
    total_ms = (time.perf_counter_ns() - start) / 1e6
    assert replies and replies[-1].end_of_response
    row = dict(text=text, gold=gold, total_ms=total_ms, first_ms=first_ms, ok=False)
    if any(r.type == pb.ERROR for r in replies):
        assert len(replies) == 1, 'Partial execution before error'
        return dict(row, ok=gold == '-', source='reject', error=replies[0].error_msg)
    assert len(replies) > 1 and all(r.type == pb.ACTION and not r.end_of_response for r in replies[:-1])
    chunks = [np.load(io.BytesIO(r.action_npz), allow_pickle=True).item() for r in replies[:-1]]
    full = dict(chunks[0])
    for k, v in full.items():
        if isinstance(v, np.ndarray):
            full[k] = np.concatenate([c[k] for c in chunks])
    meta = full['meta'] = dict(
        full['meta'],
        segment_index=0,
        segment_start_ms=0,
        prompt=text,
        segment_end_ms=chunks[-1]['meta']['segment_end_ms'],
        segment_is_final=True,
        segment_duration_ms=chunks[-1]['meta']['segment_end_ms'],
    )
    assert all(c['meta']['segment_index'] == j for j, c in enumerate(chunks))
    assert all(c['meta']['planner_source'] == meta['planner_source'] for c in chunks)
    assert all(c['meta']['standard_prompt'] == meta['standard_prompt'] for c in chunks)
    if allow_approximation or 'expression_match' in meta:
        for c, r in zip(chunks, replies):
            assert c['meta']['expression_match'] == meta['expression_match']
            assert c['meta']['omitted_actions'] == meta['omitted_actions']
            if meta['omitted_actions']:
                assert 'match=approximate omitted=cheek_puff' in r.action_description
        row.update(match=meta['expression_match'], omitted=meta['omitted_actions'])
    audit(full)
    plan = parse_fast_face(meta['standard_prompt'])
    expected = parse_fast_face(gold) if gold != '-' else None
    assert plan is not None
    ref = RegionFaceTrack(plan).export()
    for key, v in ref.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(full[key], v)
    assert meta['face_plan'] == ref['meta']['face_plan']
    row.update(
        source=meta['planner_source'],
        standard=meta['standard_prompt'],
        ok=plan == expected,
        frames=len(full['frame_times_30fps']),
        segments=len(chunks),
    )
    if first and row['ok']:
        path = directory / f'{i:03}_90hz.npy'
        with path.open('xb') as f:
            np.save(f, full, allow_pickle=True)
        row.update(file=path.name)
    return row


def benchmark(args):
    cases = list(read_cases(args.cases))
    if args.repeats < 1 or not cases or len(cases) != len(dict(cases)):
        raise ValueError('Expected unique cases and a positive repeat count')
    for x, y in cases:
        if y != '-' and parse_fast_face(x):
            raise ValueError('Expected a grammar miss')
    direct = list(dict.fromkeys((y, y) for x, y in cases if y != '-'))
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    rng = random.Random(132)
    with grpc.insecure_channel(args.address) as channel:
        grpc.channel_ready_future(channel).result(timeout=30)
        stub = rpc.VoiceAgentStub(channel)
        request(stub, '给我笑一个', '微笑', 0, args.output, False)
        for repeat in range(args.repeats):
            indexed = list(enumerate(cases + direct, 1))
            rng.shuffle(indexed)
            for i, (text, gold) in indexed:
                row = request(stub, text, gold, i, args.output, repeat == 0 and args.save)
                group = 'reject' if gold == '-' else ('fast_grammar' if i > len(cases) else 'zh_rewrite')
                records.append(dict(row, i=i, repeat=repeat, group=group))
    # Check both execution semantics and planner dispatch. A fallback that
    # happens to produce the right motion is not a direct-path measurement.
    for row in records:
        row['ok'] = row['ok'] and row['group'] == row['source']
    summary = {}
    for group in ('fast_grammar', 'zh_rewrite', 'reject'):
        selected = [r for r in records if r['group'] == group]
        summary[group] = dict(
            total=latency([r['total_ms'] for r in selected]),
            first=latency([r['first_ms'] for r in selected]),
            ok=sum(r['ok'] for r in selected),
            routes=dict(Counter(r['source'] for r in selected)),
        )
    summary['errors'] = [
        (r['text'], r['gold'], r.get('standard', r.get('error'))) for r in records if not r['ok']
    ]
    passed = not summary['errors'] and all(
        not summary[group]['total'] or summary[group]['total']['p95'] <= limit
        for group, limit in (('fast_grammar', 30), ('zh_rewrite', 1000))
    )
    summary['passed'] = passed
    (args.output / 'records.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False))
    if not passed:
        raise RuntimeError('RPC acceptance failed. See report.json for coverage, latency and mismatches.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address', default='127.0.0.1:50062', help='Trusted operator-controlled server')
    p.add_argument('--cases', type=Path, default=HERE / 'acceptance.tsv')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--save', action='store_true')
    benchmark(p.parse_args())


if __name__ == '__main__':
    main()
