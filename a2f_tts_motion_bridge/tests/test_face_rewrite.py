import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from a2f_tts_motion_bridge.motion_core.fast_face_prompt import parse_fast_face
from a2f_tts_motion_bridge.motion_core.face_rewrite import resolve_prompt
from a2f_tts_motion_bridge.motion_core.prompt_region import NAMES, NEUTRAL, RegionFaceTrack, plan_prompt
from a2f_tts_motion_bridge.motion_core.standalone_face import ACTIONS, TONES
from a2f_tts_motion_bridge.entrypoints.prompt_face_server import PromptFaceService, pb


class ChineseGrammarTests(TestCase):
    def test_exact_hold_units(self):
        for literal, ms in [
            ('两秒', 2000),
            ('一秒半', 1500),
            ('两秒半', 2500),
            ('三点五秒钟', 3500),
            ('半秒', 500),
            ('0秒', 0),
            ('0.001秒', 1),
            ('十秒', 10000),
            ('五百毫秒', 500),
            ('一千零五毫秒', 1005),
            ('一千二百三十四毫秒', 1234),
            ('两千零一十毫秒', 2010),
            ('一百零一毫秒', 101),
            ('十毫秒', 10),
            ('一万毫秒', 10000),
        ]:
            with self.subTest(literal):
                (action,) = parse_fast_face(f'请闭眼，保持{literal}！')['actions']
                self.assertEqual((action['hold_ms'], action['strength']), (ms, 0.6))

    def test_timeline_and_overlap(self):
        acts = parse_fast_face('先闭眼，保持两秒；同时抬眉半秒；然后微笑；最后眨眼')['actions']
        self.assertEqual([a['offset_ms'] for a in acts], [0, 0, 2500, 4000])
        acts = parse_fast_face('一边眯眼，一边微笑，接着抬眉')['actions']
        self.assertEqual([a['offset_ms'] for a in acts], [0, 0, 1500])
        acts = parse_fast_face('请先温柔地微笑，保持半秒，再完全闭眼一秒半')['actions']
        self.assertEqual(acts[1]['offset_ms'], 1700)
        self.assertEqual(acts[1]['strength'], 1.0)
        self.assertEqual(parse_fast_face('微笑，强度75%，持续2秒')['actions'][0]['strength'], 0.75)
        self.assertEqual(parse_fast_face('微笑，保持2秒，强度0.75')['actions'][0]['hold_ms'], 2000)
        both = parse_fast_face('闭上左眼同时眨一下右眼')
        self.assertEqual(len(both['actions']), 2)

    def test_tempo_and_spoken_strength(self):
        a, b, c = parse_fast_face('先慢眨眼，然后缓慢闭眼强度为百分之七十，最后快速微笑')['actions']
        self.assertEqual(
            (a['attack_ms'], a['hold_ms'], a['release_ms'], a['strength']), (200, 80, 400, 1.0)
        )
        self.assertEqual(
            (b['attack_ms'], b['hold_ms'], b['release_ms'], b['strength']), (500, 1000, 700, 0.7)
        )
        self.assertEqual((c['attack_ms'], c['release_ms'], c['strength']), (120, 200, 0.6))
        self.assertEqual([x['offset_ms'] for x in [a, b, c]], [0, 680, 2880])
        self.assertEqual(parse_fast_face('微笑强度零点五'), parse_fast_face('微笑强度50％'))
        self.assertEqual(parse_fast_face('我想让你先眨眼然后微笑'), parse_fast_face('眨眼再微笑'))
        self.assertEqual(
            parse_fast_face('先闭眼，然后一边微笑一边抬眉'), parse_fast_face('闭眼再微笑同时抬眉')
        )
        for text in ('闭眼强度百分之八十%', '强度百分之一百零一', '慢慢快速微笑', '微笑缓慢'):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_fast_face(text)

    def test_asr_and_numeric_formats(self):
        cases = {
            '请你一边眯眼一边微笑': '眯眼同时微笑',
            '闭眼 3s 后再抬眉': '闭眼保持3秒然后抬眉',
            '闭眼，并维持两秒钟': '闭眼保持2秒',
            '微笑，强度0.8，保持 500ms': '微笑，强度80%保持半秒',
            '你可以先闭眼随后微笑吗？': '闭眼然后微笑',
            '麻烦你先抬眉，接着再闭眼。': '抬眉然后闭眼',
        }
        for x, y in cases.items():
            with self.subTest(x):
                self.assertIsNotNone(parse_fast_face(x))
                self.assertEqual(parse_fast_face(x), parse_fast_face(y))

    def test_malformed_and_unsafe(self):
        for text in [
            '一边闭眼',
            '先微笑',
            '先闭眼再',
            '先闭眼再再微笑',
            '微笑然后不要皱眉',
            '待会儿眨眼',
            '闭眼一秒到三秒',
            '微笑，强度-0.2',
            '如果开心就微笑',
            '你能解释“闭眼”吗',
            '闭眼或者微笑',
            '先闭眼一边微笑',
            '微笑一边抬眉',
            '眨眼；然后；微笑',
            '闭眼保持负一秒',
        ]:
            with self.subTest(text):
                try:
                    self.assertIsNone(parse_fast_face(text))
                except ValueError:
                    pass
        for text in [
            '眼睛闭上，保持负一秒',
            '闭眼保持11秒',
            '闭眼十一秒',
            '微笑保持-1秒',
            '闭眼保持十秒半',
            '闭眼保持1.1111秒',
            '闭眼零点零零零一秒',
            '微笑，强度110%',
            '微笑，强度1.1',
            '轻微微笑，强度50%',
            '微笑同时微笑',
            '眨眼同时闭上左眼',
            '闭眼同时温柔微笑',
            '然后'.join(['微笑'] * 9),
            '然后'.join(['微笑保持10秒'] * 7),
        ]:
            with self.subTest(text), self.assertRaises(ValueError):
                parse_fast_face(text)

    def test_time_series_and_real_direction(self):
        track, source = plan_prompt('先完全闭眼两秒再微笑')
        self.assertEqual(source, 'fast_grammar')
        p = track.export()
        self.assertEqual(p['motor_values_30fps'].shape, (369, 13))
        v = p['motor_values_30fps']
        np.testing.assert_allclose(v[18:199, 4:6], 0.0, atol=1e-12)
        np.testing.assert_array_equal(v[18:199, 6:8], 1.0)
        np.testing.assert_array_equal(v[:226, 8:12], 0.5)
        np.testing.assert_allclose(v[243, [9, 11]], 0.632)
        np.testing.assert_array_equal(v[225:, 4:8], 0.5)
        np.testing.assert_array_equal(v[-1], NEUTRAL)
        np.testing.assert_array_equal(v[:, 12], 0.0)

    def test_vectorized_sampling_matches_scalar_under_interruption(self):
        rng = np.random.default_rng(132)
        for n in range(30):

            def random_action():
                kind = str(rng.choice(ACTIONS))
                return dict(
                    action=kind,
                    tone=str(rng.choice(TONES)),
                    side=str(
                        rng.choice(['left', 'right'] if kind == 'wink' else ['left', 'right', 'both'])
                    ),
                    offset_ms=int(rng.choice([0, 0, 100, 250, 300, 800])),
                    attack_ms=300,
                    hold_ms=int(rng.integers(0, 500)),
                    release_ms=400,
                    strength=float(rng.choice([0, 0.6, 0.9])),
                )

            plan = dict(actions=[random_action() for _ in range(8)], unsupported=False)
            cancel = 0.655 if n % 2 else None
            t = RegionFaceTrack(plan, cancel_at_s=cancel)
            times = np.r_[rng.random(65) * 2.2, [0.0, 0.1, 0.3, 0.655, 0.8, 0.855, 3.0]]
            base = rng.random((len(times), 13))
            gate = rng.random(len(times))
            expected = base.copy()
            for i, x in enumerate(times):
                pose = t.session.sample(min(x, cancel) if cancel is not None else x)
                w = 1.0
                if cancel is not None and x >= cancel:
                    z = min(1.0, (x - cancel) / 0.2)
                    w = 1.0 - z * z * (3.0 - 2.0 * z)
                for k in t.channels:
                    col = NAMES.index(k)
                    scale = 1.0 - gate[i] if 'mouth' in k else 1.0
                    expected[i, col] = np.clip(
                        base[i, col] + (pose[k] - NEUTRAL[col]) * w * scale, 0.0, 1.0
                    )
            np.testing.assert_allclose(t.apply(times, base, gate), expected, rtol=0.0, atol=1e-13)


class RewriteTests(TestCase):
    def test_batch_order_and_parameters(self):
        rewriter = Mock()
        rewriter.rewrite_batch.return_value = ['闭上左眼', '微笑']
        r = resolve_prompt('先把左眼闭上两秒，同时抬右眉，再给我笑一个，强度70%', rewriter=rewriter)
        rewriter.rewrite_batch.assert_called_once_with(['把左眼闭上', '给我笑一个'])
        self.assertEqual(r.source, 'zh_rewrite')
        self.assertEqual(r.plan, parse_fast_face('闭上左眼保持2秒同时抬右眉然后微笑，强度70%'))
        self.assertEqual(parse_fast_face(r.standard), r.plan)
        self.assertEqual([a['offset_ms'] for a in r.plan['actions']], [0, 0, 2500])

    def test_fast_does_not_touch_rewriter(self):
        rewriter = Mock()
        r = resolve_prompt('微笑然后抬眉', rewriter=rewriter)
        self.assertEqual(r.source, 'fast_grammar')
        rewriter.rewrite_batch.assert_not_called()

    def test_decline_no_fallthrough(self):
        for text in [
            '不要闭眼',
            '微笑然后别皱眉',
            '如果我笑了就跟着笑',
            '今天的天气好吗',
            '翻译“微笑”',
            '眨两次眼睛',
            '眨眼睛的速度很快',
            '微笑真的很慢',
            '双眼正在眨眼',
            '帮我张大嘴巴笑',
            '露齿笑',
            '鼓着腮帮子笑一下',
            '把脸颊鼓起来微笑',
            '咧开嘴笑一个',
            '先笑然后把下巴张开',
            '闭眼，保持十六秒',
        ]:
            rewriter = Mock()
            with self.subTest(text), self.assertRaises(ValueError):
                resolve_prompt(text, rewriter=rewriter)
            rewriter.rewrite_batch.assert_not_called()
        rewriter = Mock()
        for bad in [
            None,
            [None],
            [],
            ['拒绝'],
            ['微笑然后闭眼'],
            ['闭上右眼'],
            ['闭眼'],
            ['抬左眉'],
            ['闭上左眼保持三秒'],
            ['闭上左眼', '微笑'],
            ['闭上左眼！'],
        ]:
            rewriter.rewrite_batch.return_value = bad
            with self.subTest(bad), self.assertRaises(ValueError):
                resolve_prompt('把左眼合上', rewriter=rewriter)

    def test_modifiers_belong_to_the_input(self):
        cases = [
            ('麻烦你把眼睛睁得圆一点', '明显睁大眼', '轻微睁大眼'),
            ('你把眼睛眯成一条缝', '轻微眯眼', '眯眼'),
            ('给我个淡淡的笑脸', '微笑', '轻微微笑'),
            ('把眉毛往上抬一点', '抬眉', '轻微抬眉'),
            ('小助手麻烦合一下眼睛呀', '闭眼', '闭眼'),
            ('双眼合上，强度65%', '轻微闭眼', '闭眼强度65%'),
            ('调皮地笑一个', '微笑', '调皮微笑'),
            ('右眼先给我眨那么一下', '眨一下右眼', '眨一下右眼'),
            ('再来个眨眼动作吧', '眨眼', '眨眼'),
            ('请你眨一下两只眼呗', '眨眼', '眨眼'),
            ('麻烦慢慢合起双眼，强度为百分之五十', '闭眼', '缓慢闭眼强度50%'),
            ('试试慢眨眼吧', '眨眼', '缓慢眨眼'),
        ]
        for raw, prediction, gold in cases:
            with self.subTest(raw):
                model = Mock()
                model.rewrite_batch.return_value = [prediction]
                output = resolve_prompt(raw, rewriter=model)
                self.assertEqual(output.source, 'zh_rewrite')
                self.assertEqual(output.plan, parse_fast_face(gold))
                self.assertEqual(parse_fast_face(output.standard), output.plan)

    def test_conflicting_modifiers_and_invented_tone(self):
        for raw, prediction in [
            ('稍微用力皱一皱眉头', '皱眉'),
            ('轻轻闭上眼睛，强度60%', '闭眼'),
            ('请你合上双眼', '调皮闭眼'),
            ('麻烦你温柔地生气地笑一个', '微笑'),
            ('请你眨两次眼呗', '眨眼'),
            ('再来一次', '眨眼'),
        ]:
            with self.subTest(raw), self.assertRaises(ValueError):
                model = Mock()
                model.rewrite_batch.return_value = [prediction]
                resolve_prompt(raw, rewriter=model)

    def test_region_fps_checked_before_allocation(self):
        from a2f_tts_motion_bridge.motion_core.prompt_region import RegionPromptSession

        session = RegionPromptSession(parse_fast_face('微笑'), 'fps', {})
        for fps in (True, 60, 0, -1, 100000):
            with self.subTest(fps), self.assertRaisesRegex(ValueError, 'fps'):
                next(session.segments(export_fps=fps))

    def test_required_strength_preserved(self):
        rewriter = Mock()
        rewriter.rewrite_batch.return_value = ['闭眼']
        with self.assertRaises(ValueError):
            resolve_prompt('双眼请完全闭上', rewriter=rewriter)

    def test_service_returns_all_or_nothing(self):
        rewriter = Mock()
        service = PromptFaceService(rewriter=rewriter)
        ctx = Mock()
        ctx.is_active.return_value = True
        req = pb.AudioRequest(
            request_id='test', end_of_stream=True, meta={'prompt': '先把眼睛闭上两秒再笑一下'}
        )
        rewriter.rewrite_batch.return_value = ['闭眼', '拒绝']
        result = list(service.StreamSession(iter([req]), ctx))
        self.assertEqual([r.type for r in result], [pb.ERROR])
        rewriter.rewrite_batch.return_value = ['闭眼', '微笑']
        result = list(service.StreamSession(iter([req]), ctx))
        self.assertTrue(result[-1].end_of_response)
        self.assertTrue(all('source=zh_rewrite' in r.action_description for r in result[:-1]))
        chunks = [np.load(io.BytesIO(r.action_npz), allow_pickle=True).item() for r in result[:-1]]
        self.assertEqual(chunks[0]['meta']['export_fps'], 90)
        self.assertEqual(chunks[0]['meta']['planner_source'], 'zh_rewrite')
        self.assertEqual(chunks[0]['meta']['face_plan'][1]['offset_ms'], 2500)
        full = np.concatenate([c['motor_values_30fps'] for c in chunks])
        self.assertEqual(full.shape, (369, 13))

    def test_fast_cli_does_not_load_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'motion.npy'
            result = subprocess.run(
                [
                    sys.executable,
                    '-m',
                    'a2f_tts_motion_bridge.entrypoints.generate_prompt_face',
                    '--base',
                    'missing',
                    '--rewrite-adapter',
                    'missing',
                    '--prompt',
                    '先闭眼两秒再微笑',
                    '--output',
                    str(dest),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(result.stdout)['source'], 'fast_grammar')
            self.assertEqual(np.load(dest, allow_pickle=True).item()['motor_values_30fps'].shape, (369, 13))
