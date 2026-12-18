"""Optional upstream T2F / A2F selection for VoiceAgent clients.

The caller decides whether it extracted a command and supplies a lazy stream
of the robot's reply audio. Do not pass the user's microphone audio here.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import math

from ..motion_core.emotion_control import canonical_emotion
from ..protocol.voiceagent_generated import ActionImageMediaStream_pb2 as pb

_EMOTIONS = {
    '开心': 'joy',
    '高兴': 'joy',
    '微笑': 'joy',
    '快乐': 'joy',
    '生气': 'anger',
    '愤怒': 'anger',
    '伤心': 'sadness',
    '难过': 'sadness',
    '委屈': 'sadness',
    '悲伤': 'sadness',
    '惊讶': 'amazement',
    '惊喜': 'amazement',
    '调皮': 'cheekiness',
    '俏皮': 'cheekiness',
    '得意': 'cheekiness',
    '鬼脸': 'cheekiness',
    '恐惧': 'fear',
    '害怕': 'fear',
    '厌恶': 'disgust',
    '悲痛': 'grief',
    '疼痛': 'pain',
    '气喘': 'outofbreath',
    '自然': 'neutral',
}


def reply_emotion(expression):
    """Map the upstream response label, never infer emotion from rejected text."""
    if not isinstance(expression, str):
        return 'neutral'
    value = expression.strip()
    try:
        return canonical_emotion(_EMOTIONS.get(value, value))
    except ValueError:
        return 'neutral'


@dataclass(frozen=True)
class RoutedResponse:
    route: str
    reason: str
    response: pb.AudioResponse


def stream_expression(
    t2f,
    a2f,
    *,
    request_id: str,
    expression_request: str | None,
    reply_audio: Callable[[], Iterable[pb.AudioRequest]],
    expression: str = 'neutral',
    allow_approximation: bool = False,
    t2f_timeout: float = 1.0,
    audio_timeout: float = 60.0,
) -> Iterator[RoutedResponse]:
    """Select the route once. A rejected command produces only a T2F error.

    Only a chat request may open A2F or consume reply_audio. Transport
    errors and malformed streams are reported to the caller.

    Caller owns the channels. reply_audio must return a fresh, finite stream
    of PCM16 requests (with an end marker) if invoked. Only audio, sample
    format and session identity are carried over. Do not leak prompt, file
    controls or stale per-chunk emotion parameters to A2F.
    """
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('A request ID is required')
    if expression_request is not None and not isinstance(expression_request, str):
        raise ValueError('Expected extracted text or None')
    if type(allow_approximation) is not bool:
        raise ValueError('Expected boolean allow_approximation')
    for timeout in (t2f_timeout, audio_timeout):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Timeout must be finite and positive')
    prompt = (expression_request or '').strip()
    if expression_request is not None:
        if not prompt:
            return
        meta = {'prompt': prompt, 'export_fps': '90', 'region': 'all'}
        if allow_approximation:
            meta['allow_approximation'] = 'true'
        req = pb.AudioRequest(request_id=request_id, end_of_stream=True, meta=meta)
        call = t2f.StreamSession(iter([req]), timeout=t2f_timeout)
        try:
            started = False
            for response in call:
                if not started:
                    if response.type == pb.ERROR:
                        yield RoutedResponse('t2f', 't2f_rejected', response)
                        return
                    if response.type != pb.ACTION or not response.action_npz:
                        raise RuntimeError('Expected a T2F action or rejection')
                    started = True
                yield RoutedResponse('t2f', 'command', response)
                if response.end_of_response or response.type == pb.ERROR:
                    return
            raise RuntimeError('Incomplete T2F stream' if started else 'Empty T2F stream')
        finally:
            if hasattr(call, 'cancel'):
                call.cancel()

    emotion = reply_emotion(expression)

    def requests():
        seen_audio = False
        for i, chunk in enumerate(reply_audio()):
            if chunk.codec != pb.PCM16:
                raise ValueError('Reply audio must use PCM16')
            seen_audio |= bool(chunk.audio_chunk)
            if chunk.end_of_stream and not seen_audio:
                raise ValueError('No reply audio')
            yield pb.AudioRequest(
                request_id=request_id,
                session_id=chunk.session_id or request_id,
                codec=pb.PCM16,
                sample_rate=chunk.sample_rate,
                channels=chunk.channels,
                audio_chunk=chunk.audio_chunk,
                end_of_stream=chunk.end_of_stream,
                meta={'emotion': emotion, 'output_fps': '90'} if i == 0 else {},
            )
            if chunk.end_of_stream:
                return
        raise ValueError('Missing reply audio end marker')

    call = a2f.StreamSession(requests(), timeout=audio_timeout)
    try:
        for response in call:
            yield RoutedResponse('a2f', 'chat', response)
            if response.end_of_response:
                return
        raise RuntimeError('Incomplete A2F stream')
    finally:
        if hasattr(call, 'cancel'):
            call.cancel()
