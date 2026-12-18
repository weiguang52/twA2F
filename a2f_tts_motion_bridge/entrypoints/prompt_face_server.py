"""Independent prompt -> motor NPY service using existing VoiceAgent wire types."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import grpc
from ..motion_core.standalone_face import PromptFacePlanner, PromptFaceSession
from ..motion_core.expression_poses import POSES
from ..motion_core.face_rewrite import FaceRewriter, resolve_prompt
from ..motion_core.prompt_region import RegionPromptSession
from ..protocol.voiceagent_generated import ActionImageMediaStream_pb2 as pb
from ..protocol.voiceagent_generated import ActionImageMediaStream_pb2_grpc as rpc


class PromptFaceService(rpc.VoiceAgentServicer):
    def __init__(self, planner=None, fast_prompts=False, *, rewriter=None):
        self.rewriter = rewriter
        self.planner = planner
        self.fast_prompts = fast_prompts
        self.lock = threading.Lock()

    def StreamSession(self, request_iterator, context):
        request_id = ''
        try:
            req = next(iter(request_iterator))
            request_id = req.request_id or 'prompt-face'
            if req.audio_chunk or not req.end_of_stream:
                raise ValueError('Send one audio-free request with end_of_stream=true')
            meta = dict(req.meta)
            if set(meta) - {
                'prompt',
                'face_plan',
                'export_fps',
                'segment_ms',
                'region',
                'baseline_dofs',
                'speech_gate',
                'cancel_at_s',
                'allow_approximation',
            }:
                raise ValueError('Unknown prompt-face meta field')
            if ('prompt' in meta) == ('face_plan' in meta):
                raise ValueError('Provide exactly one of prompt or face_plan')
            if 'allow_approximation' in meta and (
                'prompt' not in meta or meta['allow_approximation'] not in ('true', 'false')
            ):
                raise ValueError('allow_approximation must be true/false with prompt')
            route = 'plan'
            result = None
            if 'prompt' in meta:
                result = resolve_prompt(
                    meta['prompt'],
                    rewriter=self.rewriter,
                    planner=self.planner,
                    fast=self.fast_prompts,
                    lock=self.lock,
                    allow_approximation=meta.get('allow_approximation') == 'true',
                )
                route, plan = result.source, result.plan
            else:
                plan = meta['face_plan']
            regional = any(k in meta for k in ('region', 'baseline_dofs', 'speech_gate', 'cancel_at_s'))
            # New rewrite mode uses one absolute clock for every prompt, including
            # direct hits. Preserve legacy plan-only and non-regional wire behavior.
            preset = route == 'fast_grammar' and any(a['action'] in POSES for a in plan['actions'])
            enhanced = result is not None and (self.rewriter is not None or route == 'zh_dialogue' or preset)
            if result and result.omitted:
                route += ' match=approximate omitted=' + ','.join(result.omitted)
            session = (
                RegionPromptSession(plan, request_id, meta, resolved=result)
                if regional or enhanced
                else PromptFaceSession(plan, request_id)
            )
            for segment in session.segments(
                int(meta.get('export_fps', 90 if enhanced else 30)), int(meta.get('segment_ms', 640))
            ):
                if not context.is_active():
                    return
                yield pb.AudioResponse(
                    request_id=request_id,
                    ts=int(time.time() * 1000),
                    type=pb.ACTION,
                    action_npz=segment.npy_bytes,
                    action_description=f'Prompt face segment #{segment.segment_index} source={route}',
                    model_version=f'motorstream|segment_ms={segment.end_ms - segment.start_ms}|segment_idx={segment.segment_index}|start_ms={segment.start_ms}|end_ms={segment.end_ms}|final={int(segment.is_final)}',
                    end_of_response=False,
                )
            yield pb.AudioResponse(request_id=request_id, ts=int(time.time() * 1000), end_of_response=True)
        except StopIteration:
            return
        except (ValueError, TypeError) as exc:
            yield pb.AudioResponse(
                request_id=request_id,
                ts=int(time.time() * 1000),
                type=pb.ERROR,
                error_msg=str(exc),
                end_of_response=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', help='Local Qwen3 model; omitted means plan-only mode')
    p.add_argument('--rewrite-adapter', help='Chinese LoRA with --base, implies --fast-prompts')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--listen', default='127.0.0.1:50062')
    p.add_argument(
        '--fast-prompts',
        action='store_true',
        help='Enable strict command grammar before optional Qwen3 fallback',
    )
    args = p.parse_args()
    if args.rewrite_adapter and not args.base:
        p.error('--rewrite-adapter requires --base')
    planner = rewriter = None
    if args.rewrite_adapter:
        rewriter = FaceRewriter(args.base, args.rewrite_adapter, args.device)
        rewriter.rewrite_batch(['笑一笑'])
    elif args.base:
        planner = PromptFacePlanner(args.base, args.device)
    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    rpc.add_VoiceAgentServicer_to_server(
        PromptFaceService(planner, args.fast_prompts, rewriter=rewriter), server
    )
    if not server.add_insecure_port(args.listen):
        raise RuntimeError('Cannot bind prompt-face service')
    server.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(2).wait()


if __name__ == '__main__':
    main()
