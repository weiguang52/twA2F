import unittest
import numpy as np
from a2f_tts_motion_bridge.motion_core.prompt_region import RegionFaceTrack,plan_prompt,NAMES,NEUTRAL

class RegionTests(unittest.TestCase):
    def test_export_cannot_truncate_active_expression(self):
        track,_=plan_prompt('请轻轻闭上左眼，保持2秒。')
        with self.assertRaises(ValueError):track.export(duration_s=.8)
        full=track.export(duration_s=3.)
        np.testing.assert_array_equal(full['motor_values_30fps'][-1],NEUTRAL.astype(np.float32))
        plan={'actions':[{k:v for k,v in a.items() if k!='id'} for a in track.session.actions],'unsupported':False}
        cancelled=RegionFaceTrack(plan,cancel_at_s=.5)
        with self.assertRaises(ValueError):cancelled.export(duration_s=.6)
        result=cancelled.export(duration_s=.8)
        np.testing.assert_array_equal(result['motor_values_30fps'][-1],NEUTRAL.astype(np.float32))

    def test_strength_is_monotonic_across_actions_and_sides(self):
        from a2f_tts_motion_bridge.motion_core.standalone_face import ACTIONS
        for action in ACTIONS:
            for side in ('left','right','both'):
                if action=='wink' and side=='both':continue
                amplitudes=[]
                for strength in (0.,.25,.6,1.):
                    plan={'actions':[dict(action=action,side=side,strength=strength,tone='neutral',
                        attack_ms=200,hold_ms=500,release_ms=300,offset_ms=0)],'unsupported':False}
                    track=RegionFaceTrack(plan)
                    values=track.apply(np.array([0.,.4,1.1]))
                    np.testing.assert_array_equal(values[0],NEUTRAL)
                    np.testing.assert_array_equal(values[-1],NEUTRAL)
                    amplitudes.append(np.abs(values[1]-NEUTRAL))
                self.assertTrue(np.all(np.diff(amplitudes,axis=0)>=-1e-12),(action,side))

    def test_unilateral_and_moving_baseline(self):
        track,source=plan_prompt('请轻轻闭上左眼，保持2秒。')
        times=np.arange(0,3,1/90);base=np.tile(NEUTRAL,(len(times),1))
        base[:,NAMES.index('jaw_y')]=.2+.1*np.sin(times*8)
        base[:,NAMES.index('right_inner_brow_y')]=.5+.1*np.sin(times)
        out=track.apply(times,base,np.ones(len(times)))
        for k in NAMES:
            if k not in track.channels:np.testing.assert_array_equal(out[:,NAMES.index(k)],base[:,NAMES.index(k)])
        self.assertLess(out[90,NAMES.index('left_upper_lid_y')],.5)
        self.assertEqual(source,'fast_grammar')
        np.testing.assert_array_equal(out[0],base[0]);np.testing.assert_array_equal(out[-1],base[-1])

    def test_speech_protection_and_partial_gate(self):
        track,_=plan_prompt('请温柔地微笑，保持2秒。')
        times=np.array([1.,1.1]);base=np.tile(NEUTRAL,(2,1));base[:,NAMES.index('jaw_y')]=.3
        closed=track.apply(times,base,np.ones(2));quiet=track.apply(times,base,np.zeros(2))
        partial=track.apply(times,base,np.full(2,.5))
        for k in NAMES:
            if 'mouth' in k or k=='jaw_y':
                i=NAMES.index(k);np.testing.assert_array_equal(closed[:,i],base[:,i])
                np.testing.assert_allclose(partial[:,i],(quiet[:,i]+base[:,i])/2)

    def test_region_mask_chunk_and_cancel(self):
        t,_=plan_prompt('请温柔地微笑，保持2秒。')
        plan={'actions':[{k:v for k,v in a.items() if k!='id'} for a in t.session.actions],'unsupported':False}
        track=RegionFaceTrack(plan,'left_mouth',cancel_at_s=1.)
        times=np.arange(0,4,1/90)
        all_values=track.apply(times)
        split=np.concatenate([track.apply(x) for x in np.array_split(times,7)])
        np.testing.assert_array_equal(all_values,split)
        np.testing.assert_array_equal(all_values[times>=1.2],np.tile(NEUTRAL,(sum(times>=1.2),1)))
        for k in NAMES:
            if k not in track.channels:self.assertTrue(np.all(all_values[:,NAMES.index(k)]==NEUTRAL[NAMES.index(k)]))

    def test_export_clock_and_invalid(self):
        t,_=plan_prompt('抬起右眉，保持1.5秒')
        d=t.export();self.assertEqual(d['meta']['export_fps'],90)
        self.assertEqual(d['motor_values_30fps'].shape[1],13)
        np.testing.assert_allclose(np.diff(d['frame_times_30fps']),1/90,atol=1e-6)
        for times in ([float('nan')],[-1]):
            with self.assertRaises(ValueError):t.apply(times)
        with self.assertRaises(ValueError):t.apply([1],np.zeros((1,12)))
        with self.assertRaises(ValueError):t.apply([1],speech_gate=[2])
        with self.assertRaises(ValueError):plan_prompt('不要闭眼')
        with self.assertRaises(ValueError):RegionFaceTrack({'actions':[],'unsupported':True})
