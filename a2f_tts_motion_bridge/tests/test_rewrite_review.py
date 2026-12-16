import json
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import threading
import io
from unittest.mock import Mock
import numpy as np

from a2f_tts_motion_bridge.preview.rewrite_review import ReviewServer


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rewriter = Mock()
        self.server = ReviewServer(0, self.rewriter)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True
        )
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def post(self, text, origin=None):
        data = json.dumps({'text': text}).encode()
        headers = {'Content-Type': 'application/json', 'Origin': origin or self.url}
        with urlopen(Request(self.url + '/motion', data, headers), timeout=3) as res:
            return np.load(io.BytesIO(res.read()), allow_pickle=True).item()

    def test_review_page_and_motion(self):
        with urlopen(self.url, timeout=2) as res:
            page = res.read().decode()
            self.assertIn('function drawFace', page)
            self.assertIn('const A2F =', page)
            self.assertNotIn('/* NPY_DECODER */', page)
            self.assertEqual(res.headers['Cache-Control'], 'no-store')
        self.rewriter.rewrite_batch.return_value = ['微笑']
        result = self.post('请先抬眉再笑一下')
        self.assertEqual(result['meta']['planner_source'], 'zh_rewrite')
        self.assertEqual(result['meta']['standard_prompt'], '抬眉；然后微笑')
        self.assertEqual(result['motor_values_30fps'].shape, (279, 13))
        self.assertEqual(self.post('微笑')['meta']['planner_source'], 'fast_grammar')
        self.rewriter.rewrite_batch.assert_called_once_with(['笑一下'])

    def test_refusals_and_local_only(self):
        for x, origin, status in [
            ('不要闭眼', None, 422),
            ('微笑', 'https://example.org', 403),
            ('今天开心吗', None, 422),
            ('闭眼保持-1秒', None, 422),
        ]:
            with self.subTest(x), self.assertRaises(HTTPError) as err:
                self.post(x, origin)
            self.assertEqual(err.exception.code, status)
        self.rewriter.rewrite_batch.assert_not_called()
