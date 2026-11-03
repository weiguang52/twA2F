import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
import grpc
import numpy as np
from a2f_tts_motion_bridge.entrypoints.prompt_face_server import PromptFaceService,pb,rpc
from a2f_tts_motion_bridge.motion_core.prompt_region import NAMES,NEUTRAL,RegionPromptSession,plan_prompt

class RegionRpcTests(unittest.TestCase):
    def test_real_rpc_global_clock_and_pose_protection(self):
        server=grpc.server(ThreadPoolExecutor(max_workers=1))
        rpc.add_VoiceAgentServicer_to_server(PromptFaceService(fast_prompts=True),server)
        port=server.add_insecure_port('127.0.0.1:0');server.start()
        try:
            pose=dict(zip(NAMES,NEUTRAL));pose['jaw_y']=.3;pose['left_mouth_y']=.7
            request=pb.AudioRequest(request_id='regional-rpc',end_of_stream=True,meta={
                'prompt':'请轻轻闭上左眼，保持2秒。','region':'left_eyes','export_fps':'90',
                'segment_ms':'640','speech_gate':'1','baseline_dofs':json.dumps(pose)})
            with grpc.insecure_channel(f'127.0.0.1:{port}') as channel:
                replies=list(rpc.VoiceAgentStub(channel).StreamSession(iter([request]),timeout=10))
            self.assertTrue(replies[-1].end_of_response)
            chunks=[];times=[]
            for r in replies[:-1]:
                self.assertEqual(r.type,pb.ACTION)
                d=np.load(io.BytesIO(r.action_npz),allow_pickle=True).item()
                chunks.append(d['motor_values_30fps']);times.extend(d['frame_times_30fps'])
                self.assertEqual(d['meta']['segmentation_clock'],'global_fixed_rate')
            values=np.concatenate(chunks)
            self.assertEqual(len(values),234)
            np.testing.assert_allclose(np.diff(times),1/90,atol=1e-6)
            for i,k in enumerate(NAMES):
                if k not in ('left_upper_lid_y','left_lower_lid_y'):
                    self.assertTrue(np.all(values[:,i]==np.float32(pose[k])))
            self.assertLess(values[:,NAMES.index('left_upper_lid_y')].min(),.5)
        finally:server.stop(0).wait()

    def test_segmentation_partition_independence(self):
        track,_=plan_prompt('微笑');plan={'actions':[{k:v for k,v in a.items() if k!='id'} for a in track.session.actions],'unsupported':False}
        s=RegionPromptSession(plan,'partition',{'region':'all'})
        series=[]
        for step in (320,640,1000):
            ds=[np.load(io.BytesIO(seg.npy_bytes),allow_pickle=True).item() for seg in s.segments(90,step)]
            series.append(np.concatenate([d['motor_values_30fps'] for d in ds]))
        for v in series[1:]:np.testing.assert_array_equal(v,series[0])
        for meta in ({'region':'left_eyes'},{'baseline_dofs':'{}'},{'speech_gate':'nan'}):
            with self.assertRaises(ValueError):RegionPromptSession(plan,'bad',meta)
