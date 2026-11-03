"""Generate a complete 90Hz facial NPY from a prompt or validated action plan."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from ..motion_core.prompt_region import RegionFaceTrack,plan_prompt,REGIONS,NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prompt');group.add_argument('--plan',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base',help='Optional local Qwen3 base for grammar misses')
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--region',choices=sorted(REGIONS),default='all')
    p.add_argument('--fps',type=int,choices=[30,90],default=90)
    p.add_argument('--duration',type=float)
    p.add_argument('--baseline',type=Path,help='Trusted local numeric Nx13 NPY, already aligned to the output clock')
    p.add_argument('--speech-gate',type=Path,help='Numeric N-vector NPY aligned with baseline')
    p.add_argument('--cancel-at',type=float)
    args=p.parse_args()
    if args.output.exists():p.error('Output exists; use a new path')
    if args.output.suffix!='.npy':p.error('Output must end in .npy')
    started=time.perf_counter()
    if args.plan:plan=json.loads(args.plan.read_text(encoding='utf-8'));source='validated_plan'
    else:
        from ..motion_core.prompt_context import validate_prompt_context
        validate_prompt_context(args.prompt)
        from ..motion_core.fast_face_prompt import parse_fast_face
        plan=parse_fast_face(args.prompt);source='fast_grammar'
        if plan is None:
            if not args.base:p.error('Prompt is outside the exact grammar; configure --base')
            from ..motion_core.standalone_face import PromptFacePlanner
            track,source=plan_prompt(args.prompt,PromptFacePlanner(args.base,args.device))
            plan={'actions':[{k:v for k,v in a.items() if k!='id'} for a in track.session.actions],'unsupported':False}
    track=RegionFaceTrack(plan,args.region,args.cancel_at)
    baseline=np.load(args.baseline,allow_pickle=False) if args.baseline else None
    gate=np.load(args.speech_gate,allow_pickle=False) if args.speech_gate else None
    payload=track.export(args.fps,baseline,gate,args.duration)
    payload['meta'].update(prompt=args.prompt,planner_source=source,generation_s=time.perf_counter()-started)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:np.save(f,payload,allow_pickle=True)
    print(json.dumps({'output':str(args.output),'frames':len(payload['frame_times_30fps']),
        'fps':args.fps,'source':source,'region':args.region,'channels':list(track.channels)},ensure_ascii=False))


if __name__=='__main__':main()
