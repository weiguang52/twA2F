"""Unit and local two-service tests. No remote endpoints or robot required."""

from concurrent import futures
import io
import os
import unittest
from unittest.mock import Mock

import grpc
import numpy as np

from a2f_tts_motion_bridge.entrypoints.expression_router import stream_expression, reply_emotion
from a2f_tts_motion_bridge.entrypoints.prompt_face_server import PromptFaceService, pb, rpc


def reply_audio():
    for i in range(2):
        pcm = (np.sin(np.arange(8000) * 0.08) * 2200).astype('<i2').tobytes()
        yield pb.AudioRequest(
            session_id='turn',
            request_id='other',
            codec=pb.PCM16,
            sample_rate=16000,
            channels=1,
            audio_chunk=pcm,
            end_of_stream=i == 1,
            meta={'prompt': '微笑', 'emotion': 'sad', 'save_server_npy': 'true', 'emotion_mix': '{"joy":1}'},
        )


class RPCError(grpc.RpcError):
    def __init__(self, status):
        self.status = status

    def code(self):
        return self.status


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.t2f, self.a2f = Mock(), Mock()
        self.error = pb.AudioResponse(end_of_response=True, type=pb.ERROR, error_msg='unsupported')
        self.t2f.StreamSession.return_value = iter([self.error])
        self.a2f.StreamSession.return_value = iter([pb.AudioResponse(end_of_response=True)])
        self.audio = Mock(side_effect=reply_audio)

    def route(self, prompt='做个鬼脸', **kw):
        return list(
            stream_expression(
                self.t2f, self.a2f, request_id='unit', expression_request=prompt, reply_audio=self.audio, **kw
            )
        )

    def test_only_explicit_commands_reach_t2f(self):
        self.assertEqual(self.route(None)[0].reason, 'chat')
        self.t2f.StreamSession.assert_not_called()
        self.assertEqual(reply_emotion('调皮'), 'cheekiness')
        self.assertEqual(reply_emotion('angry'), 'anger')
        self.assertEqual(reply_emotion('???'), 'neutral')
        self.assertEqual(reply_emotion({'emotion': 'joy'}), 'neutral')

    def test_blank_command_is_not_chat(self):
        for text in ('', '  ', '\t'):
            self.assertEqual(self.route(text), [])
        self.t2f.StreamSession.assert_not_called()
        self.a2f.StreamSession.assert_not_called()
        self.audio.assert_not_called()

    def test_rejected_command_yields_only_the_t2f_error(self):
        # A mislabeled action following a terminal error must never be consumed.
        self.t2f.StreamSession.return_value = iter(
            [self.error, pb.AudioResponse(type=pb.ACTION, action_npz=b'bad')]
        )
        result = self.route('鼓起腮帮子', expression='伤心')
        self.assertEqual([(r.route, r.reason) for r in result], [('t2f', 't2f_rejected')])
        self.assertEqual(result[0].response, self.error)
        self.assertFalse(result[0].response.action_npz)
        self.a2f.StreamSession.assert_not_called()
        self.audio.assert_not_called()

    def test_empty_or_invalid_t2f_response_never_opens_a2f(self):
        for responses in ([], [pb.AudioResponse(end_of_response=True)], [pb.AudioResponse(type=pb.ACTION)]):
            with self.subTest(responses=responses):
                self.t2f.StreamSession.return_value = iter(responses)
                with self.assertRaises(RuntimeError):
                    self.route()
        self.a2f.StreamSession.assert_not_called()
        self.audio.assert_not_called()

    def test_chat_forwards_only_reply_audio_and_own_emotion(self):
        result = self.route(None, expression='伤心')
        self.assertEqual([(r.route, r.reason) for r in result], [('a2f', 'chat')])
        self.t2f.StreamSession.assert_not_called()
        args, _ = self.a2f.StreamSession.call_args
        sent = list(args[0])
        self.assertEqual(dict(sent[0].meta), {'emotion': 'sadness', 'output_fps': '90'})
        self.assertFalse(sent[1].meta)
        self.assertEqual([s.audio_chunk for s in sent], [a.audio_chunk for a in reply_audio()])
        self.assertTrue(sent[-1].end_of_stream)
        self.assertTrue(all(s.request_id == 'unit' and s.session_id == 'turn' for s in sent))

    def test_never_issue_a_second_motion_after_first_action(self):
        action = pb.AudioResponse(type=pb.ACTION, action_npz=b'data')
        self.t2f.StreamSession.return_value = iter([action, self.error])
        self.assertEqual([r.response for r in self.route()], [action, self.error])
        self.t2f.StreamSession.return_value = iter([action])
        with self.assertRaises(RuntimeError):
            self.route()

        def broken():
            yield action
            raise RPCError(grpc.StatusCode.UNAVAILABLE)

        self.t2f.StreamSession.return_value = broken()
        with self.assertRaises(RPCError):
            self.route()
        self.a2f.StreamSession.assert_not_called()
        self.audio.assert_not_called()

    def test_t2f_rpc_failures_propagate_without_switching_sources(self):
        for status in (
            grpc.StatusCode.DEADLINE_EXCEEDED,
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.CANCELLED,
            grpc.StatusCode.UNAUTHENTICATED,
        ):
            with self.subTest(status=status):
                self.t2f.StreamSession.side_effect = RPCError(status)
                with self.assertRaises(RPCError) as raised:
                    self.route()
                self.assertEqual(raised.exception.code(), status)
        self.a2f.StreamSession.assert_not_called()
        self.audio.assert_not_called()

    def test_reject_malformed_control_before_dispatch(self):
        for kwargs in (
            dict(allow_approximation='false'),
            dict(t2f_timeout=-1),
            dict(audio_timeout=float('nan')),
        ):
            with self.assertRaises(ValueError):
                self.route(**kwargs)
        self.t2f.StreamSession.assert_not_called()
        self.a2f.StreamSession.assert_not_called()

    def test_audio_must_be_complete(self):
        for sequence in (
            [],
            [pb.AudioRequest(codec=pb.PCM16, end_of_stream=True)],
            [pb.AudioRequest(codec=pb.PCM16, audio_chunk=b'12')],
        ):
            self.audio.side_effect = lambda: iter(sequence)
            self.a2f.StreamSession.side_effect = lambda it, timeout: list(it)
            with self.assertRaises(ValueError):
                self.route(None)


@unittest.skipUnless(os.getenv('A2F_TEST_MODEL'), 'Set A2F_TEST_MODEL for ONNX integration')
class LocalServicesTest(unittest.TestCase):
    def serve(self, service):
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        rpc.add_VoiceAgentServicer_to_server(service, server)
        port = server.add_insecure_port('127.0.0.1:0')
        self.assertTrue(port)
        server.start()
        self.addCleanup(lambda: server.stop(0).wait(5))
        channel = grpc.insecure_channel(f'127.0.0.1:{port}')
        self.addCleanup(channel.close)
        return rpc.VoiceAgentStub(channel)

    def test_real_onnx_for_chat_only(self):
        from a2f_tts_motion_bridge.entrypoints.tts_action_npy_server import VoiceAgentCompat
        from a2f_tts_motion_bridge.motion_core.a2f_stream_infer import A2FModelRuntime

        path = os.environ['A2F_TEST_MODEL']
        runtime = A2FModelRuntime(path, force_cpu=True, warmup=1)
        a2f = self.serve(VoiceAgentCompat(path, runtime=runtime))
        t2f = self.serve(PromptFaceService(fast_prompts=True))
        cheek = '把腮帮子鼓起来装作很委屈的样子'
        for text, allow, expected, n in [
            ('挤一下左眼', False, 't2f', 32),
            (cheek, False, 't2f', 0),
            ('不要眨眼', False, 't2f', 0),
            (cheek, True, 't2f', 207),
            (None, False, 'a2f', 90),
        ]:
            with self.subTest(text=text, allow=allow):
                audio = Mock(side_effect=reply_audio)
                events = list(
                    stream_expression(
                        t2f,
                        a2f,
                        request_id='loopback',
                        expression_request=text,
                        reply_audio=audio,
                        expression='调皮',
                        allow_approximation=allow,
                    )
                )
                self.assertTrue(events[-1].response.end_of_response)
                self.assertEqual({e.route for e in events}, {expected})
                self.assertEqual(audio.call_count, int(expected == 'a2f'))
                if n == 0:
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0].reason, 't2f_rejected')
                    self.assertEqual(events[0].response.type, pb.ERROR)
                    self.assertFalse(events[0].response.action_npz)
                    continue
                self.assertFalse([e.response.error_msg for e in events if e.response.type == pb.ERROR])
                clips = [
                    np.load(io.BytesIO(e.response.action_npz), allow_pickle=True).item()
                    for e in events
                    if e.response.action_npz
                ]
                self.assertTrue(clips)
                pose = np.concatenate([p['motor_values_30fps'] for p in clips])
                self.assertEqual(pose.shape, (n, 13))
                self.assertTrue(np.isfinite(pose).all())
                for p in clips:
                    self.assertEqual(p['meta']['export_fps'], 90)
                    if expected == 'a2f':
                        self.assertEqual(p['meta']['emotion'], 'cheekiness')
                    else:
                        self.assertEqual(p['meta']['omitted_actions'], ['cheek_puff'] if allow else [])
