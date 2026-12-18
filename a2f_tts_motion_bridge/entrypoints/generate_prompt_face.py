"""Generate a complete 90Hz facial NPY from a prompt or validated action plan."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from ..motion_core.prompt_region import RegionFaceTrack, REGIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prompt')
    group.add_argument('--plan', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--base', help='Optional local Qwen3 base for grammar misses')
    p.add_argument('--rewrite-adapter', type=Path, help='Local Chinese rewrite LoRA for --base')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--region', choices=sorted(REGIONS), default='all')
    p.add_argument('--fps', type=int, choices=[30, 90], default=90)
    p.add_argument('--duration', type=float)
    p.add_argument(
        '--baseline', type=Path, help='Trusted local numeric Nx13 NPY, already aligned to the output clock'
    )
    p.add_argument('--speech-gate', type=Path, help='Numeric N-vector NPY aligned with baseline')
    p.add_argument('--cancel-at', type=float)
    p.add_argument(
        '--allow-approximation', action='store_true', help='Permit the documented cheek-puff omission'
    )
    args = p.parse_args()
    if args.plan and args.allow_approximation:
        p.error('--allow-approximation requires --prompt')
    result = None
    if args.output.exists():
        p.error('Output exists; use a new path')
    if args.output.suffix != '.npy':
        p.error('Output must end in .npy')
    started = time.perf_counter()
    standard = None
    if args.plan:
        plan = args.plan.read_text(encoding='utf-8')
        source = 'validated_plan'
    else:
        from ..motion_core.face_rewrite import FaceRewriter, direct_prompt, resolve_prompt
        from ..motion_core.standalone_face import PromptFacePlanner

        if args.rewrite_adapter and not args.base:
            p.error('--rewrite-adapter requires --base')
        try:
            # A direct CPU request must not initialize PyTorch or load weights.
            planner = rewriter = None
            result = direct_prompt(args.prompt, allow_approximation=args.allow_approximation)
            if result is None and args.base:
                if args.rewrite_adapter:
                    rewriter = FaceRewriter(args.base, args.rewrite_adapter, args.device)
                else:
                    planner = PromptFacePlanner(args.base, args.device)
            result = result or resolve_prompt(
                args.prompt, planner=planner, rewriter=rewriter, allow_approximation=args.allow_approximation
            )
        except ValueError as exc:
            p.error(str(exc))
        plan, source, standard = result.plan, result.source, result.standard
    track = RegionFaceTrack(plan, args.region, args.cancel_at)
    baseline = np.load(args.baseline, allow_pickle=False) if args.baseline else None
    gate = np.load(args.speech_gate, allow_pickle=False) if args.speech_gate else None
    payload = track.export(args.fps, baseline, gate, args.duration)
    payload['meta'].update(prompt=args.prompt, generation_s=time.perf_counter() - started)
    if result:
        payload['meta'].update(result.metadata())
    else:
        payload['meta'].update(planner_source=source, standard_prompt=standard)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        np.save(f, payload, allow_pickle=True)
    print(
        json.dumps(
            {
                'output': str(args.output),
                'frames': len(payload['frame_times_30fps']),
                'fps': args.fps,
                'source': source,
                'omitted_actions': payload['meta'].get('omitted_actions', []),
                'expression_match': payload['meta'].get('expression_match'),
                'standard_prompt': standard,
                'region': args.region,
                'channels': list(track.channels),
            },
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
