"""Regression tests for live Chinese expression requests on the 13-DOF face."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from a2f_tts_motion_bridge.entrypoints.prompt_face_server import PromptFaceService, pb
from a2f_tts_motion_bridge.motion_core.expression_poses import WORDS
from a2f_tts_motion_bridge.motion_core.face_rewrite import resolve_prompt, verify_rewrite
from a2f_tts_motion_bridge.motion_core.fast_face_prompt import parse_fast_face
from a2f_tts_motion_bridge.motion_core.prompt_region import RegionFaceTrack, NAMES, NEUTRAL
from a2f_tts_motion_bridge.training.dialogue.make_pairs import HERE
from a2f_tts_motion_bridge.training.rewrite.make_pairs import read_cases

CHEEK = '把腮帮子鼓起来装作很委屈的样子'


def pose(text, t=0.6, **opts):
    result = resolve_prompt(text)
    track = RegionFaceTrack(result.plan)
    return dict(zip(NAMES, track.apply(np.array([t]), **opts)[0]))


class DialogueTests(TestCase):
    def test_real_world_cases_with_model_boundaries(self):
        rewrites = {'把双眼闭紧': '最大闭眼', '来个眨眼': '眨眼', '皱一下眉头': '皱眉'}
        model = Mock()
        model.rewrite_batch.side_effect = lambda batch: [rewrites[x] for x in batch]
        for raw, gold in read_cases(HERE / 'field.tsv'):
            with self.subTest(raw):
                result = resolve_prompt(raw, rewriter=model, allow_approximation=gold.startswith('~'))
                self.assertEqual(result.plan, parse_fast_face(gold.lstrip('~')))
                self.assertEqual(result.omitted, ('cheek_puff',) if gold.startswith('~') else ())
        self.assertEqual(model.rewrite_batch.call_count, 3)

    def test_explicit_matches_and_strict_opt_in(self):
        for text, standard in [
            ('给我挤挤左眼吧', '眨一下左眼'),
            ('右眼挤一下', '眨一下右眼'),
            ('用左眼使个眼色', '眨一下左眼'),
            ('麻烦你摆个有点愤怒的表情', '轻微生气脸'),
            ('请表演一下开心的样子', '开心脸'),
            ('假装你很伤心', '明显伤心脸'),
            ('请给大家做个鬼脸', '鬼脸'),
            ('撇撇嘴两秒', '撇嘴保持2秒'),
            ('把右边的嘴角往下拉', '右侧撇嘴'),
            ('先装得很惊讶，再换成委屈的表情', '明显惊讶脸然后委屈脸'),
            ('眨眼慢慢微笑', '眨眼然后缓慢微笑'),
            ('缓慢眨眼微笑', '缓慢眨眼然后微笑'),
            ('眨眼笑一下两秒', '眨眼然后微笑保持2秒'),
            ('把左眼闭上右眼瞪大', '闭上左眼同时睁大右眼'),
            ('左眉抬起来，右眼眯起来，同时撇一下嘴', '抬左眉同时眯起右眼同时撇嘴'),
            ('眨眨眼笑一个', '眨眼然后微笑'),
            ('挤一下左眼顺便微笑', '眨一下左眼同时微笑'),
            ('眨一下左眼然后微笑', '眨一下左眼然后微笑'),
            ('眨一下左眼同时微笑', '眨一下左眼同时微笑'),
        ]:
            with self.subTest(text):
                model = Mock()
                result = resolve_prompt(text, rewriter=model, allow_approximation=True)
                self.assertEqual(result.plan, parse_fast_face(standard))
                self.assertEqual(result.metadata()['expression_match'], 'exact')
                self.assertFalse(result.omitted)
                model.rewrite_batch.assert_not_called()

    def test_channel_direction_and_gate(self):
        p = pose('挤一下左眼', 0.1)
        self.assertEqual(p['left_upper_lid_y'], 0)
        self.assertEqual(p['left_lower_lid_y'], 1)
        self.assertEqual(p['right_upper_lid_y'], 0.5)
        angry = pose('摆个生气的表情')
        hurt = pose('做一个委屈的表情')
        for s in ('left_', 'right_'):
            self.assertLess(angry[s + 'inner_brow_y'], angry[s + 'outer_brow_y'])
            self.assertLess(angry[s + 'outer_brow_y'], 0.5)
            self.assertLess(angry[s + 'mouth_y'], 0.5)
            self.assertGreater(hurt[s + 'inner_brow_y'], 0.5)
            self.assertLess(hurt[s + 'outer_brow_y'], 0.5)
            self.assertLess(hurt[s + 'mouth_y'], 0.5)
        skew = pose('扮个鬼脸')
        self.assertLess(skew['left_upper_lid_y'], 0.5)
        self.assertGreater(skew['right_upper_lid_y'], 0.5)
        self.assertGreater(skew['left_mouth_y'], 0.5)
        self.assertLess(skew['right_mouth_y'], 0.5)
        self.assertLess(pose('把右嘴角往下拉')['right_mouth_y'], 0.5)
        self.assertEqual(pose('把右嘴角往下拉')['left_mouth_y'], 0.5)
        base = np.linspace(0.2, 0.8, 13)[None, :]
        for name in WORDS:
            with self.subTest(name):
                actual = pose(name, baseline=base, speech_gate=[1])
                for i, k in enumerate(NAMES):
                    if 'mouth' in k or k == 'jaw_y':
                        self.assertEqual(actual[k], base[0, i])
                z = pose(name + '强度0')
                np.testing.assert_array_equal(list(z.values()), NEUTRAL)
                high = pose('最大' + name)
                self.assertTrue(all(0 <= v <= 1 for v in high.values()))
                self.assertEqual(high['jaw_y'], 0)
        self.assertEqual(len({tuple(pose(x).values()) for x in WORDS}), len(WORDS))

    def test_asymmetric_pair_then_pout_no_early_motion(self):
        text = '把左眼闭上，右眼睁大，然后撇撇嘴'
        r = resolve_prompt(text)
        self.assertEqual([a['offset_ms'] for a in r.plan['actions']], [0, 0, 1500])
        x = pose(text, 0.6)
        self.assertLess(x['left_upper_lid_y'], 0.5)
        self.assertGreater(x['right_upper_lid_y'], 0.5)
        self.assertEqual(x['left_mouth_y'], 0.5)
        y = pose(text, 2.2)
        self.assertLess(y['left_mouth_y'], 0.5)
        self.assertEqual(y['left_upper_lid_y'], 0.5)
        self.assertEqual(y['right_upper_lid_y'], 0.5)
        self.assertEqual(y['jaw_y'], 0)
        z = resolve_prompt('眨眨眼笑一个')
        self.assertEqual([a['offset_ms'] for a in z.plan['actions']], [0, 260])
        self.assertEqual(pose('眨眨眼笑一个', 0.1)['left_mouth_y'], 0.5)
        self.assertGreater(pose('眨眨眼笑一个', 0.6)['right_mouth_y'], 0.5)

    def test_reject_before_any_motion(self):
        for q in (
            '我今天很生气',
            '我今天想笑',
            '你能不能别做鬼脸',
            '眼睛往左挤一下',
            '你看我笑一个',
            '挤眼睛左边',
            '把左眼闭上了吧',
            '想笑就笑',
            '请把生气的表情发给我',
            '眼睛一眨一眨的',
            '如果我让你眨眨眼笑一个',
            '先挤挤右眼再挥挥手',
            '做个鬼脸并且吐舌头',
            '请笑一下顺便转头',
            '把腮帮子鼓起来',
            '鼓腮装作委屈然后眨眼',
            '不要' + CHEEK,
            '我想知道你会不会撇嘴',
            '做个鬼脸同时抬眉',
            '先挤一下左眼然后',
            '举个例子说明撇嘴',
            '同时做个生气脸',
            '请你闭上眼睛，然后看我眨眼',
            '一脸生气',
            '请把眼睛闭上这句话发给我',
            '撇嘴然后撇嘴然后撇嘴然后撇嘴然后撇嘴然后撇嘴然后撇嘴然后眨眨眼笑一个',
        ):
            with self.subTest(q), self.assertRaises(ValueError):
                resolve_prompt(q, allow_approximation=True)
        for bad in ('true', 'false', 1, None):
            with self.assertRaises(ValueError):
                resolve_prompt(CHEEK, allow_approximation=bad)
        with self.assertRaises(ValueError):
            resolve_prompt(CHEEK, rewriter=Mock())

    def test_rewrite_grounding_and_conflicts(self):
        model = Mock()
        model.rewrite_batch.return_value = ['生气脸']
        result = resolve_prompt('做出火冒三丈的样子然后撇撇嘴', rewriter=model)
        self.assertEqual(result.plan, parse_fast_face('生气脸然后撇嘴'))
        self.assertEqual(result.source, 'zh_rewrite')
        model.rewrite_batch.assert_called_once_with(['做出火冒三丈的样子'])
        for raw, wrong in [
            ('给我笑一个', '鬼脸'),
            ('抬眉', '生气脸'),
            ('用表情表达你很开心', '开心脸'),
            ('给我看看你愤怒的样子', '委屈脸'),
            ('给我看看你愤怒的样子', '生气脸然后撇嘴'),
            ('挤一下你的右眼', '眨一下左眼'),
            ('把左眼闭上', '左侧撇嘴'),
        ]:
            with self.subTest(raw, wrong=wrong), self.assertRaises(ValueError):
                verify_rewrite(raw, wrong)

    def test_opt_in_metadata_in_every_segment(self):
        service = PromptFaceService(fast_prompts=True)

        def call(**meta):
            req = pb.AudioRequest(request_id='ui', end_of_stream=True, meta=meta)
            return list(service.StreamSession(iter([req]), Mock()))

        for meta in [
            dict(prompt=CHEEK),
            dict(prompt=CHEEK, allow_approximation='false'),
            dict(prompt=CHEEK, allow_approximation='1'),
            dict(prompt=CHEEK, allow_approximation='yes'),
            dict(face_plan=json.dumps(parse_fast_face('微笑')), allow_approximation='true'),
        ]:
            response = call(**meta)
            self.assertEqual(len(response), 1)
            self.assertTrue(response[0].end_of_response)
            self.assertEqual(response[0].type, pb.ERROR)
        result = call(prompt=CHEEK, allow_approximation='true')
        self.assertGreater(len(result), 2)
        for r in result[:-1]:
            self.assertIn('match=approximate omitted=cheek_puff', r.action_description)
            m = np.load(io.BytesIO(r.action_npz), allow_pickle=True).item()['meta']
            self.assertEqual(m['export_fps'], 90)
            self.assertEqual(m['expression_match'], 'approximate')
            self.assertEqual(m['omitted_actions'], ['cheek_puff'])

    def test_cpu_dialogue_cli_needs_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pose.npy'
            cmd = [
                sys.executable,
                '-m',
                'a2f_tts_motion_bridge.entrypoints.generate_prompt_face',
                '--prompt',
                CHEEK,
                '--allow-approximation',
                '--output',
                str(path),
                '--base',
                '/absent',
                '--rewrite-adapter',
                '/absent',
            ]
            result = subprocess.run(cmd, capture_output=True, check=True, timeout=20)
            self.assertEqual(json.loads(result.stdout)['omitted_actions'], ['cheek_puff'])
            clip = np.load(path, allow_pickle=True).item()
            self.assertEqual(clip['motor_values_30fps'].shape, (207, 13))
            self.assertEqual(clip['meta']['expression_match'], 'approximate')

    def test_conversation_context_before_rewriter(self):
        model = Mock()
        for text in (
            '让我来皱一下眉头',
            '这样微笑一下行不行啊',
            '你眨一下左眼的姿势有点怪',
            '请给我发眨一下左眼',
            '不要做不开心的表情',
            '别来个气得不行的表情',
            '让别人做一个不高兴的表情',
        ):
            with self.subTest(text), self.assertRaises(ValueError):
                resolve_prompt(text, rewriter=model, allow_approximation=True)
        model.rewrite_batch.assert_not_called()
        for text, expected in (
            ('单眨左眼一下', '眨一下左眼'),
            ('请给我做个发怒的表情', '生气脸'),
            ('脸上带点委屈的表情吧', '轻微委屈脸'),
            ('请你扮个有点可怜兮兮的样子好吗', '轻微委屈脸'),
            ('你做个难过的样子好不好', '伤心脸'),
            ('先眨一下眼后给我笑一笑', '眨眼然后微笑'),
        ):
            with self.subTest(text):
                self.assertEqual(resolve_prompt(text).plan, parse_fast_face(expected))
