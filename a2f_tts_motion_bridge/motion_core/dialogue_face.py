"""Bounded Chinese dialogue forms for expression requests.

Whole-clause matching preserves negation and scope. Never drop an unrecognized
clause or interpret a noun mentioning an emotion as an imperative.
"""

from dataclasses import replace
import re

from .fast_face_prompt import Clause, action_for, split_commands, _clause

_HEAD = re.compile(
    r'^(?:小?机器人[，,]?|小助手[，,]?)?(?:我想让你|我希望你|我想看你|你能不能|可不可以|你可以|可以请你|你能|可以|能不能|能否|能|你|请你?|麻烦你?|劳驾|试着|试试)?'
    r'(?:给我们看看|给我看(?!看)|给我们|给我(?!看看你)|帮我|冲我|朝我|对我|向我|给大家|给咱们|给咱|对着我|请你?|帮忙|试试)?'
)
_TAIL = re.compile(
    r'(?:给(?:我|我们|大家|咱们)(?:看看|看|瞧瞧|瞅瞅)|看看)?(?:行吗|好不好|好吗|可以吗|行不行|吧|呀|啊|嘛|哦|呗|啦|呢)?[！!。]?$'
)
_REQUEST_QUESTION = re.compile(r'^(?:你能|能|你可以|可以|可不可以|可否|能否|麻烦|请|帮我|给我)')
_DEGREE = {
    '有点': '轻微',
    '有些': '轻微',
    '稍微': '轻微',
    '稍稍': '轻微',
    '轻轻': '轻微',
    '轻微': '轻微',
    '略微': '轻微',
    '很用力': '明显',
    '很': '明显',
    '特别': '明显',
    '非常': '明显',
    '明显': '明显',
    '十分': '明显',
    '超级': '明显',
    '用力': '明显',
    '使劲': '明显',
    '完全': '最大',
    '最大': '最大',
    '彻底': '最大',
}
_DEG = re.compile('(' + '|'.join(_DEGREE) + ')地?')
_SIDE = r'([左右])(?:侧|边)?(?:的|那只|的那只)?眼睛?'
_WINK = re.compile(
    rf'(?:只|单独)?(?:把|用|将|朝我|对我)?(?:'
    rf'(?:挤(?:一挤|一下|下|挤)?|眨巴(?:眨巴|一下|下)?){_SIDE}|'
    rf'{_SIDE}(?:给我|朝我|对我)?(?:挤(?:挤|一挤|一下|下)|眨巴(?:眨巴|一下)?|使(?:个|一个)?眼色))'
)
_MOUTH = re.compile(
    r'(?:只|单独)?(?:把|将|让)?(?:你的)?(?:([左右])(?:边|侧)?(?:的)?|两边(?:的)?|左右(?:两边)?(?:的)?|两个|双侧)?嘴角(?:都|给我)?'
    r'(?:(?:朝|往|向)下(?:压一压|拉一拉|弯一弯|弯弯|拉拉|压|拉|弯|撇)|压低|压下去|下压|下垂)(?:一下)?'
)
_DIRECTIONAL_POUT = re.compile(
    r'(?:把|让|只)?(?:'
    r'嘴(?:巴|角)?(?:往|向|朝)(?P<toward>[左右])(?:边|侧)?(?P<soft>轻轻|稍微|略微)?(?:一撇|撇(?:一撇|一下|下|撇)?)'
    r'|(?:往|向|朝)?(?P<side>[左右])(?:边|侧)?(?P<gentle>轻轻|稍微|略微)?(?:一撇|撇(?:一下|下|一撇|撇|个)?)(?:嘴巴?|嘴角))'
)
_POUT = re.compile(
    r'(?:(?:做出|做|来)(?:一个|个|一下))?(?:(?:往下)?撇(?:一下|下|撇|一撇|着|个|一个)?嘴巴?|(?:把)?嘴巴?(?:往下)?撇(?:一撇|一下)?)(?:的?(?:动作|表情))?'
)
_FEELINGS = {
    '生气脸': '生气 愤怒 气愤 恼火 发怒 发火 怒气冲冲 恼怒 气呼呼 气鼓鼓 气冲冲 气恼 凶巴巴 气得不行 气坏了',
    '开心脸': '开心 高兴 快乐 快乐开心 欢快 喜悦 愉快 乐呵呵 开心快乐 笑嘻嘻 美滋滋 眉开眼笑',
    '伤心脸': '伤心 悲伤 难过 伤感 失落 沮丧 忧伤 难受 悲哀 悲痛 不高兴 不开心 闷闷不乐',
    '委屈脸': '委屈 委屈巴巴 可怜兮兮 受委屈 受了委屈 可怜巴巴 可怜 受气 受了气',
    '惊讶脸': '惊讶 吃惊 惊奇 震惊 诧异 意外 惊愕 大吃一惊 惊诧',
    '惊喜脸': '惊喜 又惊又喜 喜出望外 惊喜万分',
    '调皮脸': '调皮 俏皮 淘气 顽皮 古灵精怪 调皮捣蛋',
    '得意脸': '得意 得意洋洋 自豪 小得意 骄傲 自鸣得意 洋洋得意',
    '鬼脸': '搞怪 滑稽 鬼马 搞笑 怪相',
}
_NAMES = {v: k for k, vs in _FEELINGS.items() for v in vs.split()}
_INTENT = re.compile(
    r'(?P<verb>换成|换个|变成|切换成|做出|摆出|装出|装成|装作|装得|假装|露出|露|扮成|演示|表现出|表现得|表现|模仿|展示|表演|扮演|让自己看起来|演出|演|来|做|扮|摆|给|挤|搞|试试)?'
    r'(?P<measure>一?[个副张]|一下|一脸|那种|那副|这种)?'
    r'(?P<degree>' + '|'.join(_DEGREE) + r')?'
    r'(?P<name>' + '|'.join(sorted(_NAMES, key=len, reverse=True)) + r'|鬼脸)'
    r'(?P<object>的?(?:表情|样子|神情|模样|脸|神态|感觉)|的鬼脸|鬼脸)?(?P<after>来一个|来个|一下|来)?'
)
_CHEEK = re.compile(
    r'(?:把)?(?:两边的?|两个)?(?:腮帮子?|脸颊|腮)(?:给我)?鼓(?:起来|起|着)|鼓(?:着|起)(?:两边的?|两个)?(?:腮帮子?|脸颊|腮)'
)
# Only allow an explicit, separately interpretable emotion with unsupported cheeks.
_PROXY = re.compile(
    r'(?:[，,])?(?:装作|装得|做个|做一个|摆个|摆出|露出|扮个|表现得)(很|有点|非常|稍微|特别)?委屈(?:巴巴)?(?:的样子|的表情|的模样)?'
)
_APPROX = 'cheek_puff'


def _shell(text):
    if len(text) > 96:
        return text
    if _REQUEST_QUESTION.match(text) and not re.search(r'(?:好吗|行吗|可以吗)[？?]?$', text):
        text = re.sub(r'(?:吗|么)[？?]?$', '', text)
    if text.endswith(('？', '?')) and not re.search(r'(?:好吗|行吗|可以吗|好不好|行不行)[？?]$', text):
        return text
    return _HEAD.sub('', _TAIL.sub('', text.rstrip('？?')))


def _degree(text):
    m = _DEG.match(text)
    return (_DEGREE[m[1]], text[m.end() :]) if m else ('', text)


def _intent(text):
    m = _INTENT.fullmatch(text)
    if not m:
        return None
    name = m['name']
    if name == '鬼脸':
        if m['object'] or not (m['verb'] or m['after'] or m['measure'] in ('个', '一个', '张', '一张')):
            return None
        label = '鬼脸'
    else:
        imperative = m['verb'] or m['after'] or m['measure'] in {'一个', '一张', '一副', '个', '张', '副'}
        if not (imperative or m['object'] == '脸'):
            return None
        if m['object'] in ('鬼脸', '的鬼脸') and _NAMES[name] != '鬼脸':
            return None
        label = _NAMES[name]
    return _DEGREE.get(m['degree'], '') + label


def _special(text):
    """Only newly supported forms, compatible with the original fast parser."""
    body = _shell(text)
    if re.fullmatch(
        r'(?:做出|给|来|做|露出|露)?(?:一个|个)?(?:很|非常|特别)?(?:温柔|温和|柔和|温暖)(?:地|的)?(?:微笑|笑脸|笑一下|笑一笑)',
        body,
    ):
        return '温柔微笑'
    body = re.sub(r'^(?:脸上)?带一?点(?=.+的?(?:表情|神情|样子)$)', '露出有点', body)
    body = re.sub(r'^脸上(?=露出|摆出|做出)', '', body)
    body = re.sub(r'^(假装|装作)你(?:自己)?', r'\1', body)
    body = re.sub(r'^(表现得|装得)像是稍微有点', r'\1有点', body)
    body = re.sub(r'(?<=鬼脸)(?:逗逗我|逗我一下|逗我开心|逗我笑)$', '', body)
    # A request to change the degree of a named expression.
    if m := re.fullmatch(
        r'(?:表情|表情再|让表情|装得|表现得|装作|做得|摆得|演得)(?:稍微|略微|稍稍)?(.{1,7}?)(?:一些|一点点|一点|点儿|一些些|点|些)',
        body,
    ):
        if m[1] in _NAMES:
            return '轻微' + _NAMES[m[1]]
    if result := _intent(body):
        return result
    degree, body = _degree(body)
    if body.startswith(('把', '将')):
        body = re.sub(r'^(把|将)(你的)?', r'\1', body)
    if inside := re.search(r'(?<=[眼睛])(轻轻|略微|稍微|明显|很用力|用力|使劲)地?(?=挤|眨巴)', body):
        mark = _DEGREE[inside[1]]
        if degree and degree != mark:
            raise ValueError('Conflicting wink strengths')
        degree = mark
        body = body[: inside.start()] + body[inside.end() :]
    if body in ('笑起来', '笑一笑', '笑一下给我看'):
        return degree + '微笑'
    if (m := _PAIR_EYE.fullmatch(body)) and (m[2] or m[4]):
        return _eye_action(m, degree)
    if m := _LARGE_EYES.fullmatch(body):
        if degree and degree != '明显':
            raise ValueError('Conflicting eye strengths')
        return '明显睁大' + (m[1] or '') + '眼'
    if m := re.fullmatch(r'(?:仅|只|单独|单)眨(?:一下)?([左右])(?:边|侧)?的?眼睛?(?:一下)?', body):
        return degree + '眨一下' + m[1] + '眼'
    if m := _WINK.fullmatch(body):
        return degree + '眨一下' + (m[1] or m[2]) + '眼'
    if re.fullmatch(r'眨巴(?:眨巴|一下|下)?(?:眼睛?|双眼|两只眼睛?)', body):
        return degree + '眨眼'
    return _pout(body, degree)


def _pout(body, degree):
    if body.endswith(('一点点', '一点', '点儿')):
        body = re.sub(r'一点点$|一点$|点儿$', '', body)
        degree = degree or '轻微'
    # Matching the whole predicate distinguishes “往左撇嘴” (which
    # corner to emphasize) from “眼睛往左看” (unsupported gaze).
    inside = re.search(
        r'(?<=嘴角)(?:都)?(稍微|轻轻|略微|明显|用力|使劲|完全|最大|轻微|稍稍)地?(?=往|朝|向|下|压)', body
    )
    if inside:
        if degree and degree != _DEGREE[inside[1]]:
            raise ValueError('Conflicting mouth strengths')
        degree = _DEGREE[inside[1]]
        body = body[: inside.start()] + body[inside.end() :]
    if m := re.fullmatch(
        r'(?:只|单独)?(?:用|把|让)([左右])(?:边|侧)?的?嘴角(?:往下)?撇(?:个|一下|下|撇|一撇)?嘴?', body
    ):
        return degree + m[1] + '侧撇嘴'
    if m := re.fullmatch(r'(?:嘴巴?撇|撇嘴)得(明显|轻微|用力)(?:一点|些|点)?', body):
        if degree and _DEGREE[m[1]] != degree:
            raise ValueError('Conflicting mouth strengths')
        return _DEGREE[m[1]] + '撇嘴'
    if m := _DIRECTIONAL_POUT.fullmatch(body):
        if m['soft'] or m['gentle']:
            if degree and degree != '轻微':
                raise ValueError('Conflicting mouth strengths')
            degree = '轻微'
        side = m['side'] or m['toward']
        return degree + side + '侧撇嘴'
    if re.fullmatch(r'(?:下压|压低|压一压|往下压|往下拉)(?:两边的?|两个|双侧)?嘴角(?:一下)?', body):
        return degree + '撇嘴'
    if m := re.fullmatch(
        r'(?:只|单独)?(?:把|将)?(?:撇一撇|撇一下|撇撇|撇|下压|压低)(?:你的)?([左右])(?:边|侧)?的?嘴角(?:一下)?',
        body,
    ):
        return degree + m[1] + '侧撇嘴'
    if m := _MOUTH.fullmatch(body):
        return degree + (m[1] + '侧' if m[1] else '') + '撇嘴'
    if _POUT.fullmatch(body):
        return degree + '撇嘴'
    return None


# For implied coordination, both halves must independently be known complete
# predicates. Never split arbitrary text using only the presence of body nouns.
_ATOMS = {
    '眨眼': '眼睛眨一下 眼睛眨一眨 眨完眼 眨完眼睛 眨眨眼 眨眼睛 眨眨眼睛 眨一下眼 眨一下眼睛 眨眼 眨个眼 眨一眨眼睛 眨一眨眼 眨下眼 眨下眼睛',
    '微笑': '笑 笑起来 笑一笑 笑一下 笑一个 微笑 微笑一下 露个笑脸 露出笑容 露出微笑 笑笑 来个微笑 做个笑脸 给我一个微笑 给我个微笑 给我个笑脸 露出一个微笑 露个微笑',
    '抬眉': '抬眉 抬抬眉毛 挑挑眉 挑眉 抬一下眉毛 抬起双眉',
    '皱眉': '皱眉 皱皱眉头 皱一下眉头 皱起眉头',
    '闭眼': '闭眼 闭上眼睛 合上双眼 把眼睛闭上',
    '眯眼': '眯眼 眯一下眼睛 眯起双眼 眯眯眼',
    '睁大眼': '睁大眼 睁大眼睛 瞪大双眼',
}
_ATOM_MAP = {x: y for y, xs in _ATOMS.items() for x in xs.split()}
_PAIR_BROW = re.compile(
    r'(?:把|让|将)?(?:你的)?([左右])(?:边|侧)?的?眉毛?(?:给我)?(抬起|扬起|挑起|皱起|皱一皱|抬一抬|挑一挑)(?:来|一下)?'
)
_LARGE_EYES = re.compile(
    r'(?:把|让|将)?(?:你的)?(?:([左右])(?:边|侧)?的?|双|两只)?眼睛?(?:睁|瞪)得(?:很|非常|特别|挺)(?:大|圆|开)'
)
_PAIR_EYE = re.compile(
    rf'(?:把|让|将)?(?:你的)?{_SIDE}(?:给我|也)?'
    r'(?:(轻轻|稍微|有点|略微|明显|轻微|用力|完全|彻底|最大|稍稍)地?)?'
    r'(闭上|闭紧|合上|闭着|合着|闭起来|睁大|瞪大|眯起来|眯起|眨一下|眨一眨)(一点点|一点|点儿|一些|些|点)?'
)
_PAIR_VERB = re.compile(
    r'(闭上|闭紧|合上|睁大|瞪大|眯起|眨一下|眨个|眨|挑下|抬起|抬)([左右])(?:边|侧)?(?:的)?(眼睛?|眉毛?)'
)
_EYE_VERBS = {
    '闭上': '闭上',
    '闭紧': '最大闭上',
    '合上': '闭上',
    '闭着': '闭上',
    '合着': '闭上',
    '闭起来': '闭上',
    '睁大': '睁大',
    '瞪大': '睁大',
    '眯起来': '眯起',
    '眯起': '眯起',
    '眨一下': '眨一下',
    '眨一眨': '眨一下',
    '眨个': '眨一下',
    '眨': '眨一下',
}


def _eye_action(match, degree=''):
    side, inner, verb, partial = match.groups()
    marks = {degree, _DEGREE.get(inner, ''), '轻微' if partial else '', '最大' if verb == '闭紧' else ''} - {
        ''
    }
    if len(marks) > 1:
        raise ValueError('Conflicting eye strengths')
    action = _EYE_VERBS[verb].removeprefix('最大')
    return next(iter(marks), '') + action + side + '眼'


def _atom(raw):
    raw = re.sub(r'^(?:给我|朝我|对我|冲我)(?=笑|微笑|眨|抬|撇|皱)', '', raw)
    d, word = _degree(raw)
    if word in ('微微笑一下', '微微一笑', '微微笑', '浅浅一笑', '浅笑一下'):
        return '轻微微笑'
    if word in _ATOM_MAP:
        return d + _ATOM_MAP[word]
    if m := _PAIR_BROW.fullmatch(word):
        return d + ('皱' if m[2].startswith('皱') else '抬') + m[1] + '眉'
    if m := _PAIR_EYE.fullmatch(word):
        return _eye_action(m, d)
    if m := _PAIR_VERB.fullmatch(word):
        if m[1] in _EYE_VERBS and m[3].startswith('眼'):
            if m[1] == '闭紧' and d:
                if d != '最大':
                    raise ValueError('Conflicting eye strengths')
                d = ''
            return d + _EYE_VERBS[m[1]] + m[2] + '眼'
        if m[1] not in _EYE_VERBS and m[3].startswith('眉'):
            return d + '抬' + m[2] + '眉'
    return _special(raw)


def _pair(raw):
    body = _shell(raw)
    if len(body) > 64 or len(body) < 3:
        return None
    if body.startswith('边') and body.count('边') == 2:
        first, second = body[1:].split('边')
        a, b = _atom(first), _atom(second)
        return (a, b, True) if a and b else None
    if body.count('，') + body.count(',') > 1:
        return None
    comma = re.search('[，,]', body)
    offsets = (comma.start(),) if comma else range(1, len(body))
    for pos in offsets:
        a = _atom(body[:pos])
        if not a:
            continue
        b = _atom(body[pos + int(bool(comma)) :])
        if not b:
            continue
        aa, bb = action_for(Clause(a, False)), action_for(Clause(b, False))
        if aa is None or bb is None:
            continue
        opposing = {aa['side'], bb['side']} == {'left', 'right'}
        eyes = {'close_eye', 'open_eye', 'squint'}
        if opposing and {aa['action'], bb['action']} <= eyes:
            return a, b, True
        if (
            comma
            and {aa['action'], bb['action']} & {'raise_brow', 'frown'}
            and {aa['action'], bb['action']} & eyes
        ):
            return a, b, True
        if aa['action'] == bb['action']:
            continue
        # A short voluntary blink or another complete action before a smile,
        # or two separated predicates. Same-part changes require a connector.
        if (
            aa['action'] in ('blink', 'wink', 'smile', 'raise_brow', 'frown', 'squint', 'close_eye')
            and bb['action'] in ('smile', 'blink', 'wink', 'pout', 'raise_brow', 'frown')
            and not ({aa['action'], bb['action']} <= {'wink', 'blink', 'close_eye', 'squint'})
        ):
            return a, b, False
    return None


def _normalize_dialogue(text):
    text = re.sub(r'[。！!]$', '', text.strip())
    text = re.sub(r'^(?:来(?:一遍|一下)?|好了|好啦|好|那就|机器人|小机器人|小助手)[，,]\s*', '', text)
    text = re.sub(r'^再(?=给我(?:眨|挤|做|摆|扮|撇|笑|来))', '', text)
    text = re.sub(r'[，,]跟着(?=笑|微笑|眨|撇|闭|睁|抬|皱)', '然后', text)
    text = re.sub(r'(?<=[眼睛眉嘴角])后(?=(?:给我)?(?:微笑|笑|撇|闭|眨|睁|抬))', '然后', text)
    text = re.sub(
        r'^(?:这一?回|这次|这一次|现在)(?:请你?)?(?=(?:只|把|用|请|给我|朝我|向我|做|装|摆|换|扮|来|先|挤|眨|[左右]))',
        '',
        text,
    )
    # ASR sometimes places 同时 between the subject and its verb. Only move
    # the complete body noun after a comma. Other uses keep their scope.
    text = re.sub(
        r'([，,])((?:[左右](?:边|侧)?的?)?(?:嘴角|眉毛?|眼睛?))同时(?=往|向|朝|弯|压|撇|拉|抬|提|扬|睁|眯|闭|眨|皱)',
        r'\1同时\2',
        text,
    )
    # 顺便 is a parallel connector. Do not let the model drop the other
    # predicate. A tempo adverb after a complete blink modifies the smile.
    text = re.sub(r'[，,]?顺便', '同时', text)
    text = re.sub(r'(?<=[眼睛眉嘴角])的同时', '同时', text)
    text = re.sub(
        r'(眨(?:一下|下|眨|一眨)?(?:[左右]眼|眼睛?))[，,]?(?=(?:慢慢|缓慢|快速|迅速)地?(?:微笑|笑))',
        r'\1然后',
        text,
    )
    # Require two complete predicates when scope covers an entire pair.
    lead = re.match(r'^(?:请你?|帮我)?同时', text)
    tail = re.search(r'[，,](?:两个动作|这两个动作|俩动作)(?:一起|同时)(?:做|执行|完成)$', text)
    if lead or tail:
        body = text[lead.end() if lead else 0 : tail.start() if tail else None]
        second = _clause(body, False)
        pair = _pair(second.text)
        if not pair or second.text.count('，') + second.text.count(',') != 1:
            raise ValueError('Explicit parallel form needs two complete actions')
        text = second.speed + pair[0] + '同时' + replace(second, speed='').render(pair[1])
    # An explicitly concurrent mouth predicate can join an existing
    # simultaneous eye pair. A bare sequencer always starts a new group.
    add = re.fullmatch(r'(.+?[，,].+?)[，,](?:再同时(.+)|(嘴角)也(.+))', text)
    if add:
        pair = _pair(add[1])
        third = add[2] if add[2] else add[3] + add[4]
        if pair and pair[2] and _special(third):
            text = add[1] + '同时' + third
    return text


def dialogue_clauses(text, allow_approximation=False):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError('Instruction must contain 1..2000 characters')
    if type(allow_approximation) is not bool:
        raise ValueError('allow_approximation must be a boolean')
    compact = re.sub(r'[ \t]+', '', text)
    if re.search(
        r'(?:^|然后|接着|再|同时)(?:你)?看我|看见|看到|听见|想.{1,6}就|一眨一眨的|了[吧啊呀呢]|盯着|眼睛?[左右](?:边|侧)|眼色给别人|一脸.{1,8}的样子很',
        compact,
    ):
        raise ValueError('Description or ambiguous action direction')
    if re.search(
        r'发给|发来|发过来|发一下|发出|转发|发送|拍照|拍张|录[一段个像]|视频|截图|动图|贴纸|做成|导出|传给|传过来|下载|收藏|保存|上传|合影',
        compact,
    ):
        raise ValueError('Not a live facial action')
    if re.search(
        r'让我来|让我自己|这样.+(?:行不行|可以吗|好不好|好吗|对吗)|(?:的姿势|的动作|的样子)(?:有点|有些|很|太|非常|挺|特别)?(?:奇怪|怪|真|好看|好笑|好怪|好可爱|差|像)|[寄送发]给我|给(?:我|我们|大家|咱们)发(?!怒|火)',
        compact,
    ):
        raise ValueError('Description, self-demonstration or request for media')
    text = _normalize_dialogue(text)
    clauses = split_commands(text)
    if not clauses and re.match(r'^(?:请你?|你|帮我|麻烦你?)?先', text):
        # “先眨眼，笑一下” has no explicit second linker. Require a complete pair.
        rest = re.sub(r'^(?:请你?|你|帮我|麻烦你?)?先', '', text)
        clause = _clause(rest, False)
        if _pair(clause.text):
            clauses = (clause,)
    result = []
    omitted = ()
    for c in clauses:
        if action_for(c):
            result.append(c)
            continue
        body = _shell(c.text)
        cheek = _CHEEK.match(body)
        if cheek:
            m = _PROXY.fullmatch(body[cheek.end() :])
            if not m or not allow_approximation or len(clauses) != 1:
                raise ValueError('Unsupported cheek inflation')
            result.append(replace(c, text=_DEGREE.get(m[1], '') + '委屈脸'))
            omitted = (_APPROX,)
        elif special := _special(c.text):
            result.append(replace(c, text=special))
        elif pair := _pair(c.text):
            if c.parallel:
                raise ValueError('Ambiguous nested coordination')
            a, b, parallel = pair
            # A trailing duration/strength binds to the last predicate.
            result.extend((Clause(a, False, speed=c.speed), replace(c, text=b, parallel=parallel, speed='')))
        else:
            if re.search(r'(?:往|向|朝)[左右]', c.text):
                raise ValueError('Ambiguous action direction')
            if (
                re.search(r'挤|使.*眼色', c.text)
                and '眼' in c.text
                and (not re.search(_SIDE, c.text) or re.search('笑|眉|闭|睁|眯|嘴角', c.text))
            ):
                raise ValueError('A wink needs an unambiguous side and action')
            result.append(c)
    if len(result) > 8:
        raise ValueError('Expected at most 8 actions')
    return tuple(result), omitted


# Less literal descriptions may reach the rewriter. Constrain the semantic
# family as well as the output schema so a prediction cannot invent a pose.
_MODEL_NAMES = {
    **_NAMES,
    '火冒三丈': '生气脸',
    '喜气洋洋': '开心脸',
    '满心欢喜': '开心脸',
    '开心极了': '开心脸',
    '兴高采烈': '开心脸',
}
_SEMANTIC = re.compile(
    r'(?:用表情(?:表示|表达|表现)|给我看看你|让我看看你|表现得像是|装得好像|表演出|展示出|做出|秀出|摆出|演出|扮出|表现出|模拟|呈现|展示|做|扮|摆|表演|试试|演示)'
    r'(?:一?[个张副]|一下)?(?:你|你的)?(?:像是|一脸)?'
    r'(?P<degree>' + '|'.join(_DEGREE) + r')?'
    r'(?P<name>' + '|'.join(sorted(_MODEL_NAMES, key=len, reverse=True)) + r')'
    r'(?:了|的?(?:表情|样子|神情|模样|脸|神态|感觉))?'
)


def model_pose(raw):
    if len(raw) > 80:
        return None
    m = _SEMANTIC.fullmatch(_shell(raw))
    if not m:
        return None
    return _DEGREE.get(m['degree'], '') + _MODEL_NAMES[m['name']]
