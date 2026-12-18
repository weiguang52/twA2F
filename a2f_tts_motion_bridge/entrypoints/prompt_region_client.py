"""Call a local/operator-owned prompt face server and save a complete NPY."""

import argparse
import io
import json
from pathlib import Path
import uuid
import grpc
import numpy as np
from ..protocol.voiceagent_generated import ActionImageMediaStream_pb2 as pb
from ..protocol.voiceagent_generated import ActionImageMediaStream_pb2_grpc as rpc
from ..motion_core.prompt_region import REGIONS


def fetch_motion(
    address,
    prompt,
    region='all',
    baseline=None,
    speech_gate=0.0,
    timeout=120.0,
    *,
    allow_approximation=False,
    out=None,
):
    """Decode trusted operator-owned NPY on loopback. Without out, no files are written."""
    meta = {
        'prompt': prompt,
        'region': region,
        'export_fps': '90',
        'segment_ms': '640',
        'speech_gate': str(speech_gate),
    }
    if type(allow_approximation) is not bool:
        raise ValueError('Expected boolean allow_approximation')
    if allow_approximation:
        meta['allow_approximation'] = 'true'
    if baseline is not None:
        meta['baseline_dofs'] = json.dumps(baseline, allow_nan=False)
    request = pb.AudioRequest(request_id='region-' + uuid.uuid4().hex, end_of_stream=True, meta=meta)
    chunks = []
    done = False
    with grpc.insecure_channel(address) as channel:
        for response in rpc.VoiceAgentStub(channel).StreamSession(iter([request]), timeout=timeout):
            if response.type == pb.ERROR:
                if out is not None:
                    (out / 'error.json').write_text(
                        json.dumps({'error': response.error_msg}, ensure_ascii=False)
                    )
                raise ValueError(response.error_msg)
            if response.type == pb.ACTION and response.action_npz:
                # Operator-owned server uses the repository's trusted NPY dictionary.
                payload = np.load(io.BytesIO(response.action_npz), allow_pickle=True).item()
                if payload['meta']['segment_index'] != len(chunks):
                    raise ValueError('Out-of-order segment')
                chunks.append(payload)
                if out is not None:
                    (out / f'segment_{len(chunks) - 1:03}.npy').write_bytes(response.action_npz)
            if response.end_of_response:
                done = True
    if not done or not chunks:
        raise ValueError('Response did not complete with motion data')
    if not chunks[-1]['meta'].get('segment_is_final'):
        raise ValueError('Missing final motion segment')
    for i, chunk in enumerate(chunks):
        m = chunk['meta']
        if m.get('export_fps') != 90 or m.get('segment_is_final') != (i == len(chunks) - 1):
            raise ValueError('Inconsistent segment clock or final flag')
        if any(
            m.get(k) != chunks[0]['meta'].get(k)
            for k in (
                'planner_source',
                'standard_prompt',
                'expression_match',
                'omitted_actions',
                'face_plan',
                'motor_names',
            )
        ):
            raise ValueError('Inconsistent T2F metadata')
    full = {}
    for key, value in chunks[0].items():
        if isinstance(value, np.ndarray):
            full[key] = np.concatenate([c[key] for c in chunks], axis=0)
    full['meta'] = dict(
        chunks[0]['meta'],
        segment_index=0,
        segment_start_ms=0,
        segment_end_ms=chunks[-1]['meta']['segment_end_ms'],
        segment_duration_ms=chunks[-1]['meta']['segment_end_ms'],
        segment_is_final=True,
        prompt=prompt,
        received_segment_count=len(chunks),
    )
    times = full['frame_times_30fps']
    values = full['motor_values_30fps']
    if (
        len(times) < 1
        or not np.isfinite(times).all()
        or times[0] != 0
        or values.shape != (len(times), 13)
        or not np.isfinite(values).all()
        or not np.allclose(np.diff(times), 1 / 90, atol=3e-6)
    ):
        raise ValueError('Invalid returned trajectory')
    return full


def generate(
    address,
    prompt,
    output_dir,
    region='all',
    baseline=None,
    speech_gate=0.0,
    timeout=120.0,
    *,
    allow_approximation=False,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    full = fetch_motion(
        address,
        prompt,
        region,
        baseline,
        speech_gate,
        timeout,
        allow_approximation=allow_approximation,
        out=out,
    )
    with (out / 'motion_90hz.npy').open('xb') as f:
        np.save(f, full, allow_pickle=True)
    report = {
        'prompt': prompt,
        'source': full['meta'].get('planner_source'),
        'expression_match': full['meta'].get('expression_match'),
        'omitted_actions': full['meta'].get('omitted_actions', []),
        'standard_prompt': full['meta'].get('standard_prompt'),
        'region': region,
        'segments': full['meta']['received_segment_count'],
        'frames': len(full['frame_times_30fps']),
        'export_fps': 90,
        'duration_ms': full['meta']['segment_end_ms'],
        'output': str(out / 'motion_90hz.npy'),
    }
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address', default='127.0.0.1:50062')
    p.add_argument('--prompt', required=True)
    p.add_argument('--region', choices=sorted(REGIONS), default='all')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--baseline', type=Path, help='JSON fixed pose, all 13 named DOFs')
    p.add_argument('--speech-gate', type=float, default=0.0)
    p.add_argument('--timeout', type=float, default=120.0)
    p.add_argument('--allow-approximation', action='store_true')
    args = p.parse_args()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    print(
        json.dumps(
            generate(
                args.address,
                args.prompt,
                args.output_dir,
                args.region,
                baseline,
                args.speech_gate,
                args.timeout,
                allow_approximation=args.allow_approximation,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
