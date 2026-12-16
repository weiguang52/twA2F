"""Replay trusted, locally produced NPY fixtures against the scalar executor."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .evaluate import audit
from ...motion_core.fast_face_prompt import parse_fast_face
from ...motion_core.prompt_region import NAMES
from ...motion_core.standalone_face import PromptFaceSession


def replay(directory):
    # Both evaluate.py and rpc_benchmark.py produce a records.json. The latter
    # includes the direct grammar as well as the oral input clips.
    rows = json.loads((directory / 'records.json').read_text(encoding='utf-8'))
    if isinstance(rows, dict):
        rows = rows['rewrite']
    samples = Counter()
    controls = Counter()
    seen = set()
    for row in rows:
        if row['repeat'] or not row['ok'] or row['gold'] == '-':
            continue
        file = row.get('file') or row.get('npy')
        if not file or Path(file).name != file or file in seen:
            raise ValueError('Use a local benchmark with --save and unique files')
        seen.add(file)
        payload = np.load(directory / file, allow_pickle=True).item()
        audit(payload)
        meta = payload['meta']
        assert meta['planner_source'] == row['source']
        assert meta['standard_prompt'] == row['standard']
        ref = PromptFaceSession(parse_fast_face(row['gold']))
        assert ref.actions == meta['face_plan']
        data = payload['motor_values_30fps']
        n = (ref.duration_ms * 90 + 500) // 1000
        assert len(data) == n
        # Evaluate at exact native times. Use the original scalar channel track,
        # never the vectorized code that produced these files.
        expected = np.empty_like(data)
        clock = (np.arange(n, dtype=np.float64) / 90).astype(np.float32)
        np.testing.assert_array_equal(payload['frame_times_30fps'], clock, err_msg=file)
        for i, t in enumerate(clock):
            pose = ref.sample(float(t))
            expected[i] = [pose[k] for k in NAMES]
        np.testing.assert_array_equal(data, expected, err_msg=file)
        assert np.all(data[:, NAMES.index('jaw_y')] == 0)
        samples.update([row['source']])
        samples['frames'] += len(data)
        for action in ref.actions:
            controls[(action['action'], action['side'])] += 1
    if not seen:
        raise ValueError('No saved clips')
    return dict(
        files=len(seen),
        samples=dict(samples),
        actions={k + '/' + s: v for (k, s), v in sorted(controls.items())},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='Trusted local benchmark output created with --save')
    args = p.parse_args()
    print(json.dumps(replay(args.directory), ensure_ascii=False))


if __name__ == '__main__':
    main()
