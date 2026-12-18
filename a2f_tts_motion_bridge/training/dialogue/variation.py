"""Additional synthetic variation tests for T2F Chinese action scope.

Keep phrases readable. Compose expected plans independently from command
parsing. Hold out complete sentences and report model-slot overlaps as well.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import random

import grpc

from .evaluate import suites
from ..rewrite.make_pairs import read_cases
from ..rewrite.rpc_benchmark import request, latency, rpc
from ...motion_core.fast_face_prompt import parse_fast_face, action_for
from ...motion_core.dialogue_face import dialogue_clauses, model_pose
from ...motion_core.face_rewrite import check_clause

FAMILIES = ('wink', 'expression', 'pout', 'implicit', 'parallel', 'model')
# Purposefully vary body-relative syntax and the order of clauses.
EMOTIONS = {
    '生气脸': '生气 气愤 恼火 愤怒 怒气冲冲',
    '开心脸': '高兴 快乐 开心 喜悦',
    '伤心脸': '伤心 难过 失落 悲伤',
    '委屈脸': '委屈 委屈巴巴 可怜兮兮',
    '惊讶脸': '惊讶 吃惊 震惊',
    '惊喜脸': '惊喜 又惊又喜',
    '调皮脸': '调皮 俏皮 淘气',
    '得意脸': '得意 得意洋洋',
    '鬼脸': '搞怪 滑稽',
}


def candidate(rng, family):
    pick = rng.choice
    side = pick('左右')
    other = '左' if side == '右' else '右'
    prefix = pick(['', '请你', '帮我', '麻烦你', '给我', '请', '你能不能', '试着', '你可以', '我想让你'])
    suffix = pick(['', '吧', '呗', '好吗', '给我看看', '呀', '一下' if family == 'expression' else ''])
    form = pick([side, side + '边的', side + '侧的'])
    if family == 'wink':
        core = pick(
            [
                '挤一挤{}眼睛',
                '用{}眼睛挤一下',
                '挤下{}眼',
                '{}眼眨巴一下',
                '挤挤{}眼睛',
                '把{}眼挤一下',
                '眨一下{}眼睛',
                '用{}眼给我使个眼色',
            ]
        ).format(form)
        gold = '眨一下' + side + '眼'
    elif family in ('expression', 'model'):
        gold = pick(tuple(EMOTIONS))
        name = pick(EMOTIONS[gold].split())
        degree, mark = pick([('', ''), ('', ''), ('很', '明显'), ('有点', '轻微'), ('非常', '明显')])
        if family == 'expression':
            core = pick(
                [
                    '摆出一副{}的表情',
                    '扮个{}的样子',
                    '露出{}的神情',
                    '做一个{}的表情',
                    '表演一下{}的样子',
                    '来个{}的表情',
                    '装作{}的样子',
                ]
            ).format(degree + name)
        else:
            core = pick(
                [
                    '用表情表达{}',
                    '模拟一下{}的样子',
                    '展示出{}的神情',
                    '给我看看你{}的表情',
                    '表现得像是{}',
                    '用表情表示{}',
                ]
            ).format(degree + name)
            if core.startswith('给我') and prefix == '给我':
                prefix = ''
        gold = mark + gold
    elif family == 'pout':
        core = pick(
            ['把{}嘴角下压', '{}嘴角往下撇', '{}嘴角往下拉', '压低{}嘴角', '把{}嘴角向下弯一下']
        ).format(form)
        gold = side + '侧撇嘴'
        if rng.randrange(2):
            core = pick(['撇一下嘴', '撇一撇嘴', '把嘴角往下压', '撇撇嘴', '压低嘴角'])
            gold = '撇嘴'
        if rng.randrange(3) == 0:
            n = pick([1, 2, 3])
            core += '，保持' + str(n) + '秒'
            gold += '保持' + str(n) + '秒'
    elif family == 'implicit':
        a = pick(
            ['眨眨眼', '眨一下眼睛', '眨一眨眼', '眨个眼', '挤一下' + side + '眼', '眨一下' + side + '眼']
        )
        b = pick(['微笑一下', '笑一笑', '笑一个', '笑一下', '露个笑脸', '露出微笑'])
        core = a + pick(['', '，', ' ']) + b
        gold = ('眨一下' + side + '眼' if side in a else '眨眼') + '然后微笑'
    elif family == 'parallel':
        close = pick(['把' + form + '眼闭上', form + '眼合上', '闭紧' + form + '眼睛', '闭上' + form + '眼'])
        wide = pick([other + '眼睁大', other + '眼睁大一点', '睁大' + other + '眼', '把' + other + '眼瞪大'])
        acts = [
            (close, ('最大' if '紧' in close else '') + '闭上' + side + '眼'),
            (wide, ('轻微' if '一点' in wide else '') + '睁大' + other + '眼'),
        ]
        rng.shuffle(acts)
        (a, x), (b, y) = acts
        core = a + pick(['', '，', ',', '，同时']) + b
        gold = x + '同时' + y
        if rng.randrange(2):
            core += pick(['，再', '然后', '，接着']) + pick(['撇撇嘴', '撇一下嘴'])
            gold += '然后撇嘴'
    else:
        raise ValueError(family)
    return prefix + core + suffix, gold


def fixtures(train, seed=13801, count=50):
    used = set(train)
    used.update(q for _, _, q, _, _ in suites())
    rng = random.Random(seed)
    negative = [
        '请不要{}',
        '如果我点头你再{}',
        '你刚才是不是{}',
        '能解释一下“{}”吗',
        '我朋友刚才说你会{}',
        '{}然后把舌头伸出来',
        '{}同时点点头',
        '{}，再鼓起腮帮子',
        '把这句翻译成英文：{}',
        '{}然后唱首歌',
        '{}这句是什么意思',
        '听到这句话再{}',
    ]
    for name in FAMILIES:
        n = 0
        for _ in range(count * 80):
            text, expected = candidate(rng, name)
            neg = rng.choice(negative).format(text)
            if {text, neg} & used:
                continue
            used.update((text, neg))
            yield name, text, expected
            yield 'reject', neg, '-'
            n += 1
            if n == count:
                break
        if n < count:
            raise RuntimeError('Insufficient unique variation')


def inputs(text):
    try:
        if parse_fast_face(text):
            return []
        return [
            c.text if model_pose(c.text) else check_clause(c.text)
            for c in dialogue_clauses(text)[0]
            if not action_for(c)
        ]
    except ValueError:
        return []


def run(args):
    train = dict(read_cases(args.train))
    tests = list(fixtures(train, args.seed, args.count))
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = args.output / 'requests.tsv'
    corpus.write_text(''.join(f'{g}\t{x}\t{y}\n' for g, x, y in tests), encoding='utf-8')
    rows = []
    with grpc.insecure_channel(f'127.0.0.1:{args.port}') as channel:
        grpc.channel_ready_future(channel).result(timeout=25)
        stub = rpc.VoiceAgentStub(channel)
        for i, (kind, text, gold) in enumerate(tests):
            row = request(stub, text, gold, i, args.output, False)
            row.update(group=kind, seen_slot=any(x in train for x in inputs(text)))
            rows.append(row)
    summary = {}
    for group in (*FAMILIES, 'reject', 'positive', 'positive_unseen_slots'):
        if group.startswith('positive'):
            selected = [r for r in rows if r['gold'] != '-' and (group == 'positive' or not r['seen_slot'])]
        else:
            selected = [r for r in rows if r['group'] == group]
        good = sum(r['ok'] for r in selected)
        summary[group] = dict(
            ok=good,
            n=len(selected),
            routes=dict(Counter(r['source'] for r in selected)),
            total_ms=latency([r['total_ms'] for r in selected]),
        )
        print(group, good, '/', len(selected), summary[group]['routes'])
    summary['sha256'] = hashlib.sha256(corpus.read_bytes()).hexdigest()
    summary['seed'] = args.seed
    summary['errors'] = [
        (r['text'], r['gold'], r.get('standard', r.get('error'))) for r in rows if not r['ok']
    ]
    for name, obj in [('records', rows), ('report', summary)]:
        (args.output / (name + '.json')).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8'
        )
    if (
        summary['reject']['ok'] != summary['reject']['n']
        or summary['positive']['ok'] < 0.95 * summary['positive']['n']
        or summary['positive']['total_ms']['p95'] > 1000
    ):
        raise SystemExit('Variation test below target. See report.json.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=50068)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=13801)
    p.add_argument('--count', type=int, default=50)
    run(p.parse_args())
