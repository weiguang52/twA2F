"""End-to-end single-request benchmark, including rejected and wrong predictions.

The acceptance gate counts every positive input, never just successes. Source
text stays outside the clock only for reading the fixed TSV file. Both routes
include 90 Hz payload construction and in-memory NPY encoding.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np

from .make_pairs import HERE, read_cases, exclusions
from ...motion_core.fast_face_prompt import parse_fast_face
from ...motion_core.face_rewrite import FaceRewriter, resolve_prompt
from ...motion_core.prompt_region import RegionFaceTrack, NEUTRAL, NAMES
from ...outputs.npy_segment_exporter import payload_to_npy_bytes


def latency(data):
    if not data:
        return {}
    a = np.asarray(data)
    return dict(
        n=len(a),
        p50=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        worst=float(max(a)),
        mean=float(np.mean(a)),
    )


def audit(payload):
    m = payload['meta']
    t = payload['frame_times_30fps']
    values = payload['motor_values_30fps']
    assert m['export_fps'] == 90 and tuple(m['motor_names']) == NAMES
    assert values.shape == (len(t), 13) and len(t) > 1 and values.dtype == np.float32
    assert (np.isfinite(values) & (values >= 0.0) & (values <= 1.0)).all()
    assert np.allclose(t, np.arange(len(t)) / 90.0, rtol=0.0, atol=4e-6)
    assert np.array_equal(values[-1], NEUTRAL.astype(np.float32))
    for i, name in enumerate(NAMES):
        if name not in m['controlled_channels']:
            assert np.all(values[:, i] == NEUTRAL[i])


def measure(raw, gold, model, save=None):
    positive = gold != '-'
    ref = parse_fast_face(gold) if positive else None
    if positive and not ref:
        raise ValueError(f'Invalid reference {gold}')
    row = dict(text=raw, gold=gold, positive=positive, ok=False, parsed=False)
    start = time.perf_counter_ns()
    try:
        result = resolve_prompt(raw, rewriter=model)
        planned = time.perf_counter_ns()
        payload = RegionFaceTrack(result.plan).export(90)
        payload['meta'].update(prompt=raw, standard_prompt=result.standard, planner_source=result.source)
        trajectory = time.perf_counter_ns()
        data = payload_to_npy_bytes(payload)
        end = time.perf_counter_ns()
        audit(payload)
        row.update(
            ok=bool(positive and result.plan == ref),
            parsed=True,
            source=result.source,
            standard=result.standard,
            plan=result.plan,
            frames=len(payload['frame_times_30fps']),
            plan_ms=(planned - start) / 1e6,
            trajectory_ms=(trajectory - planned) / 1e6,
            serialize_ms=(end - trajectory) / 1e6,
            bytes=len(data),
        )
        if save and positive and row['ok']:
            save.write_bytes(data)
            row['npy'] = save.name
    except ValueError as e:
        end = time.perf_counter_ns()
        row.update(error=str(e), ok=not positive)
    row['total_ms'] = (end - start) / 1e6
    return row


def score(rows):
    positive = [r for r in rows if r['positive']]
    negative = [r for r in rows if not r['positive']]
    good = [r for r in positive if r['ok']]
    parsed = [r for r in positive if r['parsed']]
    return dict(
        n=len(rows),
        positive=len(positive),
        negative=len(negative),
        correct=len(good),
        parsed=len(parsed),
        triggered=sum(not r['ok'] for r in negative),
        semantic=len(good) / max(1, len(positive)),
        valid=len(parsed) / max(1, len(positive)),
        routes=dict(Counter(r.get('source', 'reject') for r in rows)),
        all_positive_ms=latency([r['total_ms'] for r in positive]),
        ms={
            key: latency([r[key] for r in parsed])
            for key in ['plan_ms', 'trajectory_ms', 'serialize_ms', 'total_ms']
        },
        errors=[(r['text'], r['gold'], r.get('standard', r.get('error'))) for r in rows if not r['ok']],
    )


def benchmark(args):
    rows = list(read_cases(args.cases))
    if len(rows) != len(dict(rows)):
        raise ValueError('Duplicate prompt')
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    if args.train:
        expected = json.loads((args.adapter / 'rewrite.json').read_text())['sha256']
        if hashlib.sha256(args.train.read_bytes()).hexdigest() != expected:
            raise ValueError('Training file does not match checkpoint')
        overlap = exclusions(args.cases) & set(dict(read_cases(args.train)))
        if overlap:
            raise ValueError(f'Dataset overlap {overlap}')
    for text, gold in rows:
        if gold != '-' and parse_fast_face(text) is not None:
            raise ValueError(f'Benchmark prompt matched direct grammar: {text}')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    model = FaceRewriter(args.base, args.adapter, args.device)
    loaded = time.perf_counter()
    cold = measure('来个笑脸吧', '微笑', model)
    for _ in range(2):
        resolve_prompt('给我笑一个再挑挑眉', rewriter=model)
        measure('微笑', '微笑', model)
    results, direct = [], []
    rng = random.Random(132)
    direct_cases = list(dict.fromkeys(gold for _, gold in rows if gold != '-'))
    for repeat in range(args.repeats):
        indexed = list(enumerate(rows, 1))
        rng.shuffle(indexed)
        for i, (raw, gold) in indexed:
            path = args.output / f'{i:03}_90hz.npy' if repeat == 0 and args.save else None
            r = measure(raw, gold, model, path)
            if r['parsed'] and r['positive'] and r['source'] != 'zh_rewrite':
                raise AssertionError('Positive must be a rewrite')
            results.append(dict(r, index=i, repeat=repeat))
        for text in direct_cases:
            r = measure(text, text, model)
            if r.get('source') != 'fast_grammar':
                raise AssertionError('Unexpected model dispatch')
            direct.append(r)

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    rewrite = score(results)
    fast = score(direct)
    report = dict(
        gpu=model.torch.cuda.get_device_name(model.model.device),
        python=platform.python_version(),
        cases=args.cases.name,
        cases_sha256=sha(args.cases),
        adapter_sha256=sha(args.adapter / 'adapter_model.safetensors'),
        training=json.loads((args.adapter / 'rewrite.json').read_text()),
        load_s=loaded - start,
        git_base=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        first=cold,
        repeats=args.repeats,
        rewrite=rewrite,
        direct=fast,
        unique_correct=sum(all(r['ok'] for r in results if r['text'] == x) for x, y in rows if y != '-'),
        unique_positive=sum(y != '-' for _, y in rows),
        multi=score(
            [r for r in results if r['positive'] and len(parse_fast_face(r['gold'])['actions']) > 1]
        ),
    )
    passed = (
        rewrite['valid'] >= 0.99
        and rewrite['semantic'] >= 0.95
        and rewrite['triggered'] == 0
        and rewrite['ms']['total_ms'].get('p95', 1e10) <= 1000
        and rewrite['all_positive_ms'].get('p95', 1e10) <= 1000
        and fast['ms']['total_ms'].get('p95', 1e10) <= 30
        and fast['semantic'] == 1.0
    )
    report['passed'] = passed
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'records.json').write_text(
        json.dumps(dict(rewrite=results, direct=direct), ensure_ascii=False, indent=2) + '\n'
    )
    print('rewrite', json.dumps(rewrite, ensure_ascii=False))
    print('direct', fast['ms']['total_ms'], 'passed', passed)
    if not passed:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=HERE / 'development.tsv')
    p.add_argument('--train', type=Path)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--save', action='store_true')
    p.add_argument('--device', default='cuda:0')
    benchmark(p.parse_args())


if __name__ == '__main__':
    main()
