"""Reproducible dialogue augmentation for the Chinese rewriter.

Use the original recipe for rehearsal. Remove stale negative labels for newly
supported actions. Field and transfer sentences never enter training verbatim.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random
import re

from ..rewrite.make_pairs import HERE as LEGACY, build, exclusions
from ...motion_core.face_rewrite import REJECT
from ...motion_core.fast_face_prompt import parse_fast_face

HERE = Path(__file__).parent
# Development families from the field failures. No identifier-based outputs.
EXPRESSIONS = {
    '生气脸': '愤怒 生气 气呼呼 气愤 恼火 发怒 恼怒 火冒三丈 发火 怒气冲冲 凶巴巴 气鼓鼓 气冲冲 气恼',
    '开心脸': '开心 快乐 高兴 欢快 喜悦 开心快乐 愉快 乐呵呵 笑嘻嘻 美滋滋 开心极了 眉开眼笑 喜气洋洋 满心欢喜',
    '伤心脸': '难过 伤心 悲伤 伤感 失落 沮丧 悲痛 忧伤 悲哀 难受',
    '委屈脸': '委屈 委屈巴巴 受委屈 可怜巴巴 可怜兮兮 受了委屈 可怜 受气 受了气',
    '惊讶脸': '惊讶 震惊 吃惊 惊奇 惊诧 意外 诧异 惊愕 大吃一惊',
    '惊喜脸': '惊喜 又惊又喜 喜出望外 惊喜万分',
    '调皮脸': '调皮 俏皮 淘气 顽皮 古灵精怪 调皮捣蛋',
    '得意脸': '得意 得意洋洋 自豪 小得意 骄傲 自鸣得意 洋洋得意',
    '鬼脸': '搞怪 怪相 鬼马 搞笑 滑稽',
}
EXPRESSIONS = {key: names.split() for key, names in EXPRESSIONS.items()}
FRAMES = (
    '给个{}的表情 做一副{}的表情 扮个{}的表情 给我摆个{}脸 做一个{}表情 表演一下{}的表情 '
    '做个{}的表情 模仿一下{}的样子 假装{} 表现得{} 装成{}的样子 扮成{}的样子 '
    '来一个{}的样子 来个{}的表情 露出{}的表情 露出{}的神情 表现出{}的样子 显得{} '
    '摆出{}的神情 摆出一副{}的表情 做出{}的样子 做个{}脸 看上去{} 表现一下{} 装作{}的样子 '
    '做个{}的样子 你给我来个{}的神情 演一下{}的样子 装出一副{}的模样 露出一脸{} '
    '扮一下{}的样子 让我看看你{}的样子 给我看看你{}的表情 表现出{}的神态 '
    '展示一下{}表情 演出{}的感觉 用表情表示{} 让自己看起来{} 表现得像是{}了 '
    '装出{}的表情 扮演一下{}的样子 表演一下{} 露出{}的样子 给我一个{}的表情'
).split()
PRE = '|请|来|麻烦你|给我|试着|给大家|帮我|请你|帮忙|你|现在|能不能|你可以|能否|试试|请给我|可以|你能|对着我|冲我|麻烦|你给咱|给我们|给咱们|能给我|可不可以|我想让你'.split(
    '|'
)
POST = '|吧|嘛|呗|一下|给我看看|给大家看看|行吗|好吗|啦|呀|看看|给我看|好不好|好么|试试|可以吗'.split('|')
DEGREE = [
    ('', ''),
    ('', ''),
    ('', ''),
    ('很', '明显'),
    ('有点', '轻微'),
    ('略微', '轻微'),
    ('非常', '明显'),
    ('特别', '明显'),
    ('稍微', '轻微'),
    ('有些', '轻微'),
]
WINK = (
    '挤{眼} 挤下{眼} 眨巴一下{眼} 挤挤{眼} 挤一下{眼} 眨巴眨巴{眼} 把{眼}挤一下 {眼}挤一下 '
    '用{眼}眨巴一下 {眼}挤挤 {眼}眨巴眨巴 {眼}给我挤一下 用{眼}挤一下 '
    '用{眼}使个眼色 用{眼}给我使个眼色 用{眼}朝我使眼色 只挤{眼} 朝我挤一下{眼} '
    '对我挤挤{眼} 把{眼}挤一挤 让{眼}挤一下 {眼}挤一挤 挤一挤{眼}'
).split()
POUT = (
    '撇一下嘴 撇下嘴 撇撇嘴 嘴巴撇一撇 撇一撇嘴 做个撇嘴的表情 做个撇嘴的动作 '
    '把嘴撇一下 把嘴角压下去 嘴角下压 嘴角往下弯 让嘴角向下 把嘴角往下拉拉 '
    '把两边的嘴角压低 把嘴角往下压一下 嘴角朝下弯 嘴角下垂 嘴角往下拉 '
    '嘴角压低 嘴角向下弯弯 做个撇嘴 撇嘴巴 撇下嘴巴 嘴角向下撇 嘴巴往下撇'
).split()
FUNNY = (
    '扮个鬼脸 来个鬼脸 做个滑稽的鬼脸 做一个鬼脸 扮鬼脸 搞个鬼脸 挤个鬼脸 扮个怪相 '
    '扮一个鬼脸 扮张鬼脸 做个搞怪的鬼脸 来个滑稽的表情 给我扮一下鬼脸 来个搞怪的样子'
).split()
NEGATIVE = (
    '我昨天{}了 你在{}吗 我看见他{} 你为什么要{} 你觉得{}好不好看 你会{}吗 她喜欢{} '
    '告诉我怎么{} 你能解释{}吗 不要{} 别{} 如果我让你{} 听说你会{} 你刚才是不是{} '
    '我在学{} 你怎么老是{} 你上次{}的样子很好看 我没让你{} 他让你{} '
    '你知道{}怎么说吗 {}是什么意思 {}的照片 别人说过{} 为什么要{} '
    '帮我找一张{}的图片 这句话是{} 你是不是在{} 你刚刚{}了 {}有啥意思'
).split()


def extra_candidates(rng):
    pick = rng.choice
    kind = pick(list(EXPRESSIONS) + ['wink'] * 5 + ['pout'] * 3 + ['funny'] * 2 + ['blink'])
    if kind == 'wink':
        side = pick('左右')
        eye = (
            side
            + pick(['', '边', '侧', '边的', '侧的', '边那只', '侧那只', '边的那只'])
            + pick(['眼', '眼睛'])
        )
        raw = pick(WINK).replace('{眼}', eye)
        degree = pick(['', '', '', '稍微', '轻轻', '调皮地'])
        target = {'': '', '稍微': '轻微', '轻轻': '轻微', '调皮地': '调皮'}[degree] + '眨一下' + side + '眼'
        raw = degree + raw
    elif kind == 'blink':
        raw = pick('眨巴下双眼 眨巴眼 眨巴一下眼 眨巴眨巴双眼 眨巴两只眼睛 眨巴眼睛 眼睛眨巴眨巴'.split())
        target = '眨眼'
    elif kind == 'pout':
        raw = pick(POUT)
        side = pick(['', '', '', '左', '右']) if '嘴角' in raw and '两边' not in raw else ''
        if side:
            raw = raw.replace('嘴角', side + pick(['', '侧', '边', '边的']) + '嘴角')
        degree = pick(['', '', '', '轻轻', '明显', '稍微'])
        target = (
            {'': '', '明显': '明显', '轻轻': '轻微', '稍微': '轻微'}[degree]
            + (side + '侧' if side else '')
            + '撇嘴'
        )
        raw = degree + raw
    elif kind == 'funny':
        raw = pick(FUNNY)
        target = '鬼脸'
    else:
        d, label = pick(DEGREE)
        raw = pick(FRAMES).format(d + pick(EXPRESSIONS[kind]))
        target = label + kind
    if rng.random() < 0.23:
        return pick(NEGATIVE).format(raw), REJECT
    return (pick(PRE) if rng.random() < 0.67 else '') + raw + (
        pick(POST) if rng.random() < 0.6 else ''
    ), target


def build_dialogue(size=25000, seed=138):
    rng = random.Random(seed)
    locked = set()
    for casefile in ('development', 'acceptance', 'challenge', 'extra_checks', 'holdout', 'transfer'):
        locked.update(exclusions(LEGACY / (casefile + '.tsv')))
    for casefile in ('field', 'transfer'):
        locked.update(exclusions(HERE / (casefile + '.tsv')))
    original = build(18000, 132, LEGACY / 'reviewed.tsv')
    pairs = {
        q: y
        for q, y in original
        if q not in locked and not (y == REJECT and re.search('撇嘴|鬼脸|嘴角往下|挤眼', q))
    }
    if size <= len(pairs):
        raise ValueError('Expected space for additional dialogue examples')
    for _ in range(size * 6):
        if len(pairs) >= size:
            break
        raw, target = extra_candidates(rng)
        if raw in locked or raw in pairs or parse_fast_face(raw):
            continue
        pairs[raw] = target
    if len(pairs) != size:
        raise ValueError('Unable to fill dialogue corpus')
    for label in set(pairs.values()) - {REJECT}:
        plan = parse_fast_face(label)
        if not plan or len(plan['actions']) != 1:
            raise ValueError(label)
    assert not (locked & pairs.keys())
    rows = list(pairs.items())
    rng.shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    rows = build_dialogue()
    with args.output.open('x', encoding='utf-8') as f:
        for q, y in rows:
            f.write(q + '\t' + y + '\n')
    print(
        len(rows),
        'rows, declined',
        Counter(y for _, y in rows)[REJECT],
        hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )


if __name__ == '__main__':
    main()
