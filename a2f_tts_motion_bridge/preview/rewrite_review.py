"""Loopback-only T2F review UI. No user-supplied files or robot connection."""

import argparse
import grpc
from ..entrypoints.prompt_region_client import fetch_motion
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

from ..motion_core.face_rewrite import FaceRewriter, resolve_prompt
from ..motion_core.prompt_region import RegionFaceTrack
from ..outputs.npy_segment_exporter import payload_to_npy_bytes


HERE = Path(__file__).parent


def page():
    """Use the project's existing restricted NPY decoder and 13-DOF drawing."""
    viewer = (HERE / 'a2f_visualizer.html').read_text(encoding='utf-8')
    decoder = viewer.split('<script id="npy-core">', 1)[1].split('</script>', 1)[0]
    drawing = viewer[viewer.index('function path(coords') : viewer.index('function drawWave()')].replace(
        '导入 NPY 后，这个头部将跟随动作数据播放', '等待中文指令'
    )
    return (
        (HERE / 'rewrite_review.html')
        .read_text(encoding='utf-8')
        .replace('/* NPY_DECODER */', decoder)
        .replace('/* FACE_DRAWING */', drawing)
        .encode('utf-8')
    )


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port, rewriter, rpc_port=None):
        self.rpc_port = rpc_port
        self.rewriter = rewriter
        self.html = page()
        if rpc_port is not None:
            self.html = self.html.replace(
                '耗时包括解析、改写与轨迹生成，不含传输和页面绘制。'.encode(),
                '耗时包括本机 gRPC 调用、全部轨迹分段的接收和拼接，不含网页传输和绘制。'.encode(),
            )
        self.busy = threading.BoundedSemaphore(1)
        super().__init__(('127.0.0.1', port), Handler)


class Handler(BaseHTTPRequestHandler):
    # No access logs or persistent storage of user prompts.
    def log_message(self, *args):
        pass

    def _local(self):
        try:
            host = urlsplit('http://' + self.headers.get('Host', ''))
            origin = self.headers.get('Origin')
            return (
                host.hostname in ('localhost', '127.0.0.1')
                and host.port is not None
                and not host.username
                and not host.path
                and (origin is None or origin == 'http://' + self.headers['Host'])
            )
        except ValueError:
            return False

    def _send(self, code, body, content_type='text/plain; charset=utf-8'):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._local():
            return self._send(403, 'Local only')
        if self.path in ('/', '/index.html'):
            return self._send(200, self.server.html, 'text/html; charset=utf-8')
        if self.path == '/health':
            return self._send(200, 'ok')
        return self._send(404, 'Not found')

    def do_POST(self):
        if not self._local():
            return self._send(403, 'Local only')
        if self.path != '/motion':
            return self._send(404, 'Not found')
        if self.headers.get_content_type() != 'application/json':
            return self._send(415, 'Expected JSON')
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                return self._send(413, '请输入更短的指令。')
            self.connection.settimeout(10)
            raw = json.loads(self.rfile.read(length).decode('utf-8'))
            if (
                not isinstance(raw, dict)
                or set(raw) - {'text', 'allow_approximation'}
                or not isinstance(raw.get('text'), str)
                or type(raw.get('allow_approximation', False)) is not bool
            ):
                raise ValueError('Bad input')
            text = raw['text'].strip()
            if not 0 < len(text) <= 256:
                raise ValueError('Expected 1..256 characters')
            if not self.server.busy.acquire(blocking=False):
                return self._send(429, '正在生成另一段表情，请稍后重试。')
            try:
                start = time.perf_counter()
                allow = raw.get('allow_approximation', False)
                if self.server.rpc_port is not None:
                    payload = fetch_motion(
                        f'127.0.0.1:{self.server.rpc_port}', text, timeout=8, allow_approximation=allow
                    )
                else:
                    result = resolve_prompt(text, rewriter=self.server.rewriter, allow_approximation=allow)
                    elapsed = time.perf_counter() - start
                    payload = RegionFaceTrack(result.plan).export(90)
                    payload['meta'].update(prompt=text, **result.metadata(), planning_ms=elapsed * 1000)
                payload['meta']['generation_s'] = time.perf_counter() - start
                data = payload_to_npy_bytes(payload)
            finally:
                self.server.busy.release()
        except grpc.RpcError:
            return self._send(503, '本机表情服务暂时不可用。')
        except (ValueError, TypeError) as exc:
            if str(exc) == 'Unsupported cheek inflation':
                return self._send(
                    422, '未执行。没有鼓腮通道。第 8 例可勾选近似后重新生成，或直接输入“摆个委屈的表情”。'
                )
            return self._send(422, '未执行。请明确指定动作、左右侧和时长，多个动作请用“然后”或“同时”连接。')
        return self._send(200, data, 'application/octet-stream')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rpc-port', type=int, help='Use trusted operator-owned T2F gRPC on 127.0.0.1')
    p.add_argument('--base')
    p.add_argument('--rewrite-adapter')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--port', type=int, default=18772)
    args = p.parse_args()
    if args.rpc_port is not None:
        if args.base or args.rewrite_adapter or not 1 <= args.rpc_port <= 65535:
            p.error('Use --rpc-port 1..65535 without model paths')
        model = None
    else:
        if not args.base or not args.rewrite_adapter:
            p.error('Use --base and --rewrite-adapter, or --rpc-port')
        model = FaceRewriter(args.base, args.rewrite_adapter, args.device)
        resolve_prompt('给我笑一个', rewriter=model)
    with ReviewServer(args.port, model, args.rpc_port) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
