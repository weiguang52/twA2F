"""Prompt planning and region-scoped, baseline-preserving facial trajectories."""
import math
import numpy as np
from .fast_face_prompt import parse_fast_face
from .standalone_face import PromptFaceSession, face_targets
from .settings import MOTOR_CFG

NAMES=tuple(MOTOR_CFG)
NEUTRAL=np.array([MOTOR_CFG[k]['neutral'] for k in NAMES],dtype=np.float64)
REGIONS={'all':NAMES}
for _side in ('left','right','both'):
    for _region,_fragment in [('brows','brow'),('eyes','lid'),('mouth','mouth')]:
        REGIONS[_side+'_'+_region]=tuple(k for k in NAMES if _fragment in k and
            (_side=='both' or k.startswith(_side+'_')))
REGIONS['upper_face']=REGIONS['both_brows']+REGIONS['both_eyes']


def plan_prompt(prompt, planner=None):
    plan=parse_fast_face(prompt)
    source='fast_grammar'
    if plan is None:
        if planner is None:raise ValueError('Prompt needs a configured planner; no exact grammar match')
        plan,_=planner.parse(prompt);source='qwen3'
    # Validate the neural and grammar routes through the same constructor.
    return RegionFaceTrack(plan),source


class RegionFaceTrack:
    def __init__(self,plan,region='all',cancel_at_s=None,cancel_release_s=.2):
        if region not in REGIONS:raise ValueError('Unknown facial region')
        self.session=PromptFaceSession(plan)
        self.region=region
        owned={k for a in self.session.actions for k in face_targets(a)}
        self.channels=tuple(k for k in NAMES if k in owned and k in REGIONS[region])
        if not self.channels:raise ValueError('Requested region has no channels owned by this plan')
        self.cancel_at_s=cancel_at_s
        if cancel_at_s is not None and (isinstance(cancel_at_s,bool) or not math.isfinite(cancel_at_s) or cancel_at_s<0):
            raise ValueError('Cancellation time must be finite and nonnegative')
        if isinstance(cancel_release_s,bool) or not math.isfinite(cancel_release_s) or not .05<=cancel_release_s<=3:
            raise ValueError('Cancel release must be .05..3 seconds')
        self.cancel_release_s=cancel_release_s

    @property
    def duration_s(self):return self.session.duration_ms/1000.

    def _delta(self,t):
        if self.cancel_at_s is not None and t>=self.cancel_at_s:
            age=(t-self.cancel_at_s)/self.cancel_release_s
            x=min(1.,max(0.,age));weight=1-x*x*(3-2*x)
            pose=self.session.sample(self.cancel_at_s)
        else:pose=self.session.sample(t);weight=1.
        return np.array([pose[k]-MOTOR_CFG[k]['neutral'] for k in NAMES])*weight

    def apply(self,times,baseline=None,speech_gate=None):
        times=np.asarray(times,dtype=np.float64)
        if times.ndim!=1 or not np.isfinite(times).all() or np.any(times<0):
            raise ValueError('Times must be a finite nonnegative vector')
        base=np.broadcast_to(NEUTRAL,(len(times),len(NAMES))).copy() if baseline is None else np.asarray(baseline,dtype=np.float64)
        if base.shape!=(len(times),len(NAMES)) or not np.isfinite(base).all() or np.any((base<0)|(base>1)):
            raise ValueError('Baseline must be finite Nx13 in [0,1]')
        gate=np.zeros(len(times)) if speech_gate is None else np.asarray(speech_gate,dtype=np.float64)
        if gate.shape!=(len(times),) or not np.isfinite(gate).all() or np.any((gate<0)|(gate>1)):
            raise ValueError('Speech gate must be finite N in [0,1]')
        result=base.copy()
        for row,t in enumerate(times):
            delta=self._delta(float(t))
            for name in self.channels:
                i=NAMES.index(name)
                scale=1-gate[row] if 'mouth' in name or name=='jaw_y' else 1.
                result[row,i]=np.clip(base[row,i]+delta[i]*scale,0.,1.)
        return result

    def export(self,fps=90,baseline=None,speech_gate=None,duration_s=None):
        from .motion_recorder import SessionRecorder
        from ..outputs.npy_segment_exporter import build_payload_from_recorder
        if isinstance(fps,bool) or fps not in (30,90):raise ValueError('Export fps must be 30 or 90')
        duration=self.duration_s if duration_s is None else duration_s
        if isinstance(duration,bool) or not math.isfinite(duration) or not 0<duration<=90:
            raise ValueError('Duration must be finite in (0,90] seconds')
        required=self.duration_s
        if self.cancel_at_s is not None:
            required=min(required,self.cancel_at_s+self.cancel_release_s+.1)
        if duration+1e-9<required:
            raise ValueError(f'Duration must include action release and neutral tail: at least {required:g}s')
        from ..outputs.segment_timeline import build_segment_times
        end_ms=round(duration*1000)
        times=build_segment_times(0,end_ms,fps)
        values=self.apply(times,baseline,speech_gate)
        recorder=SessionRecorder()
        for t,row in zip(times,values):
            motors=dict(zip(NAMES,row))
            features=dict(jaw_open=motors['jaw_y'],mouth_round=0.,mouth_wide=0.,mouth_left_right=0.,
                upper_face_activity=0.,eye_activity=0.,blink_like=0.)
            recorder.append_frame(float(t),np.zeros(169),features,motors)
        payload,n=build_payload_from_recorder(recorder,0,end_ms,session_id='prompt-region',segment_index=0,
            emotion='neutral',intensity=0.,is_final=True,export_fps=fps)
        payload['motor_values_30fps']=values.astype(np.float32)
        # Existing preview tools use audio length as the clip duration.
        # An explicitly silent auxiliary track preserves their time contract.
        payload['audio_16k_mono']=np.zeros(round(end_ms*16),dtype=np.float32)
        payload['meta'].update(motion_source='prompt_region_v1',region=self.region,
            controlled_channels=list(self.channels),face_plan=self.session.actions,
            composition='neutral_relative_additive',speech_mouth_protection=True,
            cancel_at_s=self.cancel_at_s,cancel_release_s=self.cancel_release_s,
            synthetic_auxiliary_channels=True,auxiliary_audio='silence_for_preview_clock',calibration_applied=False)
        return payload


class RegionPromptSession:
    """Opt-in RPC adapter. Fixed caller pose; dynamic baselines use apply()."""
    def __init__(self,plan,session_id,meta):
        from .local_actions import strict_json,identifier
        self.session_id=identifier(session_id)
        self.track=RegionFaceTrack(plan,meta.get('region','all'),
            float(meta['cancel_at_s']) if 'cancel_at_s' in meta else None)
        self.base=NEUTRAL.copy()
        if 'baseline_dofs' in meta:
            pose=strict_json(meta['baseline_dofs'])
            if not isinstance(pose,dict) or set(pose)!=set(NAMES):
                raise ValueError('baseline_dofs requires all 13 named DOFs')
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in pose.values()):
                raise ValueError('baseline_dofs requires numeric values')
            self.base=np.array([pose[k] for k in NAMES],dtype=np.float64)
        self.gate=float(meta.get('speech_gate',0))
        # Validate before streaming any partial response.
        self.track.apply([0.],self.base[None,:],np.array([self.gate]))

    def segments(self,export_fps=90,segment_ms=640):
        import copy
        from ..outputs.npy_segment_exporter import ActionSegment,payload_to_npy_bytes
        from ..outputs.segment_timeline import build_segment_times
        if type(segment_ms) is not int or not 1<=segment_ms<=10000:
            raise ValueError('segment_ms must be integer 1..10000')
        duration_ms=self.track.session.duration_ms
        times=build_segment_times(0,duration_ms,export_fps)
        full=self.track.export(export_fps,np.tile(self.base,(len(times),1)),np.full(len(times),self.gate))
        for i,start in enumerate(range(0,duration_ms,segment_ms)):
            end=min(start+segment_ms,duration_ms);final=end==duration_ms
            # One absolute export clock across all segments: no cumulative
            # per-segment rounding or phase resets at 90Hz/640ms boundaries.
            mask=(times>=start/1000)&(times<end/1000)
            payload={}
            for key,value in full.items():
                if isinstance(value,np.ndarray) and value.ndim and len(value)==len(times) and key!='audio_16k_mono':
                    payload[key]=value[mask].copy()
                elif key=='audio_16k_mono':payload[key]=value[start*16:end*16].copy()
                else:payload[key]=copy.deepcopy(value)
            payload['meta'].update(session_id=self.session_id,segment_index=i,
                segment_start_ms=start,segment_end_ms=end,segment_duration_ms=end-start,
                segment_is_final=final,baseline_kind='fixed_caller_pose',
                segmentation_clock='global_fixed_rate')
            yield ActionSegment(self.session_id,i,start,end,final,int(mask.sum()),payload_to_npy_bytes(payload))
