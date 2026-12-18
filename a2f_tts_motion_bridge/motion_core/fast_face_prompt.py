"""Strict, whole-command Chinese grammar shared by direct and rewritten prompts."""

from dataclasses import dataclass
from decimal import Decimal
import re

from .expression_poses import WORDS
from .standalone_face import face_targets, validate_face_plan

TONES = {'温柔': 'warm', '伤感': 'sad', '愤怒': 'angry', '调皮': 'playful'}
DEGREES = {
    '轻微': 0.25,
    '稍微': 0.25,
    '轻轻': 0.25,
    '普通': 0.6,
    '明显': 0.85,
    '很': 0.85,
    '最大': 1.0,
    '完全': 1.0,
}
ALIASES = {
    **{key: (kind, 'both') for key, kind in WORDS.items()},
    '微笑': ('smile', 'both'),
    '皱眉': ('frown', 'both'),
    '抬眉': ('raise_brow', 'both'),
    '抬起眉毛': ('raise_brow', 'both'),
    '闭眼': ('close_eye', 'both'),
    '睁大眼': ('open_eye', 'both'),
    '眯眼': ('squint', 'both'),
    '眨眼': ('blink', 'both'),
    '眨一下眼': ('blink', 'both'),
    '悲伤眉': ('sad_brow', 'both'),
}
for zh, side in [('左', 'left'), ('右', 'right')]:
    for pattern, kind in [
        ('抬起{}眉', 'raise_brow'),
        ('抬{}眉', 'raise_brow'),
        ('皱{}眉', 'frown'),
        ('{}眼眨一下', 'wink'),
        ('眨一下{}眼', 'wink'),
        ('闭上{}眼', 'close_eye'),
        ('睁大{}眼', 'open_eye'),
        ('眯起{}眼', 'squint'),
        ('{}侧微笑', 'smile'),
        ('{}侧撇嘴', 'pout'),
    ]:
        ALIASES[pattern.format(zh)] = kind, side


def _choices(items):
    return '|'.join(map(re.escape, sorted(items, key=len, reverse=True)))


_ACTION = re.compile(rf'(?:请)?(?:({_choices(TONES)})地?)?(?:({_choices(DEGREES)})地?)?({_choices(ALIASES)})')
_ZH = '零一二三四五六七八九'
_DIGIT = {ch: str(i) for i, ch in enumerate(_ZH)}
_DIGIT.update(两='2', 〇='0')
_VALUE = r'(?:[0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万]+(?:点[零〇一二两三四五六七八九]+)?)'
_HOLD = re.compile(
    rf'(?:[，,]?(?:保持|持续|维持|停留)?)'
    rf'(?P<number>{_VALUE}|半)(?P<unit>毫秒|秒钟?)(?P<half>半)?$'
)
_STRENGTH = re.compile(rf'[，,]?强度(?:为|是)?(百分之)?({_VALUE})([%％]?)$')
_SPEED = re.compile(r'(缓慢|慢慢|快速|迅速|慢(?=眨))地?')
_CONNECT = re.compile(
    r'[，,；;]?(然后再|接下来|随后再|随后|然后|接着再|接着|之后再|之后|最后再|最后|再|同时|并且|一边|并)'
)
_ENDING = re.compile(
    r'(?:给(?:我|大家|我们)(?:看看|看|瞧瞧))?(?:吧|啊|呀|嘛|呢|呗|哦|好吗|好不好|行吗|可以吗|行不行|吗|么)?[？?]?$'
)


def _number(value):
    if len(value) > 20:
        raise ValueError('Number is too long')
    if value == '一万':
        return Decimal(10000)
    if value == '半':
        return Decimal('.5')
    if value.isascii():
        return Decimal(value)
    integer, point, fraction = value.partition('点')
    # Chinese numerals are parsed exactly. Do not guess colloquial "一千二".
    if integer in _DIGIT:
        total = int(_DIGIT[integer])
    elif re.fullmatch(
        r'(?:[一二两三四五六七八九]千)?(?:[零〇]?[一二两三四五六七八九]百)?'
        r'(?:[零〇]?[一二两三四五六七八九]?十)?(?:[零〇]?[一二三四五六七八九])?',
        integer,
    ):
        total = 0
        last = 10000
        digit = None
        zero = False
        for ch in integer:
            if ch in '零〇':
                if not total or digit is not None:
                    raise ValueError('Ambiguous Chinese number')
                zero = True
            elif ch in _DIGIT:
                digit = int(_DIGIT[ch])
            else:
                unit = {'千': 1000, '百': 100, '十': 10}[ch]
                if (digit is None and total) or (total and (unit * 10 < last) != zero):
                    raise ValueError('Ambiguous Chinese number')
                total += (digit or 1) * unit
                last, digit, zero = unit, None, False
        if digit is not None:
            if (last > 10) != zero:
                raise ValueError('Ambiguous Chinese number')
            total += digit
    else:
        raise ValueError('Invalid Chinese number')
    return Decimal(str(total) + point.replace('点', '.') + ''.join(_DIGIT[c] for c in fraction))


def _hold_ms(m):
    value = _number(m['number'])
    if m['half']:
        if m['unit'] != '秒' or value != int(value):
            raise ValueError('Invalid half-second duration')
        value += Decimal('.5')
    ms = value if m['unit'] == '毫秒' else value * 1000
    if ms != int(ms) or not 0 <= ms <= 10000:
        raise ValueError('Hold duration must be 0..10 seconds in whole milliseconds')
    return int(ms)


@dataclass(frozen=True)
class Clause:
    """Slots outside the learned text span, kept intact through rewriting."""

    text: str
    parallel: bool
    hold_ms: int | None = None
    strength: float | None = None
    speed: str = ''

    def render(self, command):
        command = self.speed + command
        if self.strength is not None:
            command += '，强度' + format(Decimal(str(self.strength)), 'f')
        if self.hold_ms is not None:
            seconds = format(Decimal(self.hold_ms) / 1000, 'f')
            command += f'，保持{seconds}秒'
        return command


def _clause(text, parallel):
    hold = strength = None
    # Only trailing parameters have scope over the entire action.
    ending = _ENDING.search(text).group()
    core = text[: -len(ending)] if ending else text
    while True:
        m = _HOLD.search(core) or _STRENGTH.search(core)
        if m is None:
            break
        before = core[: m.start()]
        if before.endswith(
            (
                '-',
                '+',
                '负',
                '减',
                '正',
                '−',
                '.',
                '点',
                '到',
                '至',
                '或',
                '、',
                '～',
                '~',
                '约',
                '近',
                '超',
                '少于',
                '多于',
            )
        ):
            raise ValueError('Invalid or ambiguous parameter')
        if m.re is _HOLD:
            if hold is not None:
                raise ValueError('Duplicate hold')
            hold = _hold_ms(m)
        else:
            if strength is not None:
                raise ValueError('Duplicate strength')
            if m[1] and m[3]:
                raise ValueError('Repeated percentage marker')
            v = _number(m[2]) / (100 if m[1] or m[3] else 1)
            if not 0 <= v <= 1:
                raise ValueError('Strength must be 0..1 or 0..100%')
            strength = float(v)
        core = before
    # Preserve explicit tempo across the rewrite without asking a model to
    # invent timing values. Keep statements about speed outside this grammar.
    speeds = _SPEED.findall(core)
    if len(speeds) > 1:
        raise ValueError('Duplicate speed modifier')
    speed = ''
    if speeds:
        pos = _SPEED.search(core)
        if pos.end() == len(core) or core[: pos.start()].endswith(
            ('微', '轻', '同', '并', '然', '不', '否', '意', '太')
        ):
            raise ValueError('Misplaced tempo modifier')
        speed = '缓慢' if '慢' in speeds[0] else '快速'
        core = _SPEED.sub('', core)
    return Clause(core + ending, parallel, hold, strength, speed)


def split_commands(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError('Instruction must be 1..2000 characters')
    text = re.sub(r'[。！!]$', '', text.strip())
    if re.search(r'[0-9][ \t]+[0-9]', text):
        raise ValueError('Separated digit sequences')
    # The ASR frontend may insert spaces around numbers. Never join two
    # separate digit sequences or swallow punctuation between commands.
    text = re.sub(r'[ \t]+', '', text)
    text = re.sub(r'(?<=[0-9])ms(?![a-z])', '毫秒', text, flags=re.I)
    text = re.sub(r'(?<=[0-9])s(?![a-z])', '秒', text, flags=re.I)
    text = re.sub(r'并且?(?=保持|持续|维持|停留)', '', text)
    text = re.sub(r'(?<=秒)后(?:再)?[，,]?|(?<=秒钟)后(?:再)?[，,]?|(?<=秒半)后(?:再)?[，,]?', '然后', text)
    text = re.sub(r'(然后再|接着|然后|最后|之后再|之后|同时|再)[，,]', r'\1', text)
    text = re.sub(r'^(请你?)?先[，,]', r'\1先', text)
    # "两眼同时闭上" has one predicate. Parallel actions need a predicate
    # on *both* sides of the connector.
    text = re.sub(
        r'((?:左右|双|两)[两只边条侧个的]*(?:眼睛?|眉毛?))同时(?=闭|合|睁|眯|瞪|抬|挑|扬|皱|眨)',
        r'\1一起',
        text,
    )
    # 再来个 asks for one action. A bare 再 or an unspecified repetition
    # still needs an earlier action and is rejected.
    text = re.sub(r'^(?:再)(?=来(?:一)?个)', '', text)
    prefix = re.match(
        r'^(?:请你?|你能不能|你可以|你|我想让你|我希望你|可以请你|麻烦你?|帮我)?(首先|先|一边)', text
    )
    if prefix and prefix[0].startswith(('你能不能', '你可以', '可以请你')):
        text = re.sub(r'(?:吗|么)[？?]?$', '', text)
    if prefix:
        text = text[prefix.end() :]
    # A full pair 一边A一边B may also follow a completed group.
    text = re.sub(r'(然后再?|接着再?|随后再?|再)一边([^，,；;]+?)[，,]?一边', r'\1\2同时', text)
    parts = _CONNECT.split(text)
    if not all(parts) or (prefix and len(parts) < 3):
        return ()
    if len(parts) > 15:
        raise ValueError('Expected at most 8 actions')
    if bool(prefix and prefix[1] == '一边') != ('一边' in parts[1::2]):
        return ()
    if '一边' in parts[1::2] and (parts[1] != '一边' or parts[1::2].count('一边') != 1):
        return ()
    clauses = tuple(
        _clause(word, i > 0 and parts[i - 1] in ('同时', '并且', '并', '一边'))
        for i, word in enumerate(parts)
        if i % 2 == 0
    )
    if not all(c.text for c in clauses):
        return ()
    return clauses


def action_words(text):
    match = _ACTION.fullmatch(text)
    return match.groups() if match else None


def action_for(clause):
    words = action_words(clause.text)
    if not words:
        return None
    tone_word, degree, word = words
    kind, side = ALIASES[word]
    tone = TONES.get(tone_word, 'neutral')
    attack, sustain, release = 200, 1000, 300
    if kind in ('blink', 'wink'):
        attack, sustain, release = 80, 40, 140
    elif tone in ('warm', 'sad') or kind in ('hurt_face', 'sad_face'):
        attack, release = 500, 700
    elif tone == 'angry' or kind in ('angry_face', 'surprised_face', 'delighted_face'):
        attack, release = 120, 400
    if clause.speed == '缓慢':
        if kind in ('blink', 'wink'):
            attack, sustain, release = 200, 80, 400
        else:
            attack, release = 500, 700
    elif clause.speed == '快速' and kind not in ('blink', 'wink'):
        attack, release = 120, 200
    strength = DEGREES.get(degree, 1.0 if kind in ('blink', 'wink') else 0.6)
    if clause.strength is not None:
        if degree:
            raise ValueError('Duplicate strength')
        strength = clause.strength
    return dict(
        action=kind,
        side=side,
        strength=strength,
        tone=tone,
        attack_ms=attack,
        hold_ms=sustain if clause.hold_ms is None else clause.hold_ms,
        release_ms=release,
        offset_ms=0,
    )


def parse_fast_face(text):
    """No substring matches. A sequential group waits for every peer to release."""
    clauses = split_commands(text)
    if not clauses:
        return None
    actions, owned = [], set()
    start = end = 0
    for clause in clauses:
        action = action_for(clause)
        if action is None:
            return None
        if not clause.parallel:
            start = end
            owned.clear()
        keys = face_targets(action).keys()
        if owned.intersection(keys):
            raise ValueError('Simultaneous actions must control disjoint channels')
        owned.update(keys)
        action['offset_ms'] = start
        end = max(end, start + action['attack_ms'] + action['hold_ms'] + action['release_ms'])
        actions.append(action)
    plan = {'actions': actions, 'unsupported': False}
    validate_face_plan(plan)
    return plan
