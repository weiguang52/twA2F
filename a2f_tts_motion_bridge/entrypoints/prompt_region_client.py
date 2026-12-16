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


def generate(address,prompt,output_dir,region='all',baseline=None,speech_gate=0.,timeout=120.):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    meta={'prompt':prompt,'region':region,'export_fps':'90','segment_ms':'640','speech_gate':str(speech_gate)}
    if baseline is not None:meta['baseline_dofs']=json.dumps(baseline,allow_nan=False)
    request=pb.AudioRequest(request_id='region-'+uuid.uuid4().hex,end_of_stream=True,meta=meta)
    chunks=[];done=False
    with grpc.insecure_channel(address) as channel:
        for response in rpc.VoiceAgentStub(channel).StreamSession(iter([request]),timeout=timeout):
            if response.type==pb.ERROR:
                (out/'error.json').write_text(json.dumps({'error':response.error_msg},ensure_ascii=False))
                raise ValueError(response.error_msg)
            if response.type==pb.ACTION:
                # Operator-owned server uses the repository's trusted NPY dictionary.
                payload=np.load(io.BytesIO(response.action_npz),allow_pickle=True).item()
                if payload['meta']['segment_index']!=len(chunks):raise ValueError('Out-of-order segment')
                chunks.append(payload)
                (out/f'segment_{len(chunks)-1:03}.npy').write_bytes(response.action_npz)
            if response.end_of_response:done=True
    if not done or not chunks:raise ValueError('Response did not complete with motion data')
    full={}
    for key,value in chunks[0].items():
        if isinstance(value,np.ndarray):full[key]=np.concatenate([c[key] for c in chunks],axis=0)
    full['meta']=dict(chunks[0]['meta'],segment_index=0,segment_start_ms=0,
        segment_end_ms=chunks[-1]['meta']['segment_end_ms'],
        segment_duration_ms=chunks[-1]['meta']['segment_end_ms'],segment_is_final=True,
        prompt=prompt,received_segment_count=len(chunks))
    times=full['frame_times_30fps'];values=full['motor_values_30fps']
    if values.shape!=(len(times),13) or not np.isfinite(values).all() or not np.allclose(np.diff(times),1/90,atol=3e-6):
        raise ValueError('Invalid returned trajectory')
    with (out/'motion_90hz.npy').open('xb') as f:np.save(f,full,allow_pickle=True)
    report={'prompt':prompt,'source':full['meta'].get('planner_source'),
        'standard_prompt':full['meta'].get('standard_prompt'),'region':region,'segments':len(chunks),'frames':len(times),'export_fps':90,
        'duration_ms':full['meta']['segment_end_ms'],'output':str(out/'motion_90hz.npy')}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address',default='127.0.0.1:50062');p.add_argument('--prompt',required=True)
    p.add_argument('--region',choices=sorted(REGIONS),default='all')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--baseline',type=Path,help='JSON fixed pose, all 13 named DOFs')
    p.add_argument('--speech-gate',type=float,default=0.);p.add_argument('--timeout',type=float,default=120.)
    args=p.parse_args();baseline=json.loads(args.baseline.read_text()) if args.baseline else None
    print(json.dumps(generate(args.address,args.prompt,args.output_dir,args.region,baseline,args.speech_gate,args.timeout),ensure_ascii=False))


if __name__=='__main__':main()
