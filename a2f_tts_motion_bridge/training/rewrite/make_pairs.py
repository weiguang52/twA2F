"""Build aligned oral Chinese -> canonical action pairs, including abstentions.

Each row covers one action. Timing and composition are bound by the parser and
do not need to be copied by a language model. No chat logs or external API.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from ...motion_core.fast_face_prompt import parse_fast_face, split_commands
from ...motion_core.face_rewrite import REJECT, check_clause

HERE = Path(__file__).parent
# One command per line. Every alternative must preserve side and intensity.
PHRASES = """
微笑 笑 笑笑 笑一下 笑一笑 笑个 笑个吧 微笑一下 微笑一笑 来个微笑 来一个微笑 来个笑脸 做一个微笑 做个笑脸 做出微笑 露出笑容 露个笑容 露出笑脸 露出一个微笑 笑一个 来个笑容 给个笑容 笑一下下 露个微笑 嘴角上扬 往上扬起嘴角 两边嘴角上翘 把嘴角扬起来 嘴角抬一下 嘴角上扬一下 嘴角向上弯 双侧嘴角向上 把嘴角往上提一提 扬一扬嘴角 翘起嘴角
皱眉 皱眉头 皱一下眉 皱下眉头 皱一皱眉头 皱皱眉 皱起双眉 把眉头皱一下 皱一皱眉毛 把眉头皱起来 眉头皱起来 皱起眉毛 皱一下眉毛 做个皱眉 做出皱眉的表情 蹙眉 蹙一下眉头 眉头往下压 将双眉皱起 皱一下双眉 拧起眉头 收紧眉头
抬眉 抬起双眉 抬抬眉毛 抬一下眉毛 抬眉毛 抬抬眉 扬眉 扬起双眉 扬一下眉毛 眉毛上扬 扬起眉毛 挑起眉毛 挑个眉 挑眉毛 挑一下眉头 挑一挑眉毛 挑挑眉 挑下眉 抬一下眉 挑起双眉 挑眉 抬一下双眉 把双眉往上抬 眉毛抬一下 把眉毛往上挑 眉毛抬高 把左右眉毛都抬高 把眉毛往上提 让两条眉毛抬起来 双眉上抬 抬高双眉 抬起两边眉毛 眉毛扬一下 眉毛往上抬抬
闭眼 闭上眼睛 闭上眼 闭着眼睛 闭一下眼 合眼 合上双眼 闭上双眼 把眼闭上 把双眼合上 合拢眼睛 将双眼闭上 把眼睛闭起来 眼睛闭一下 眼睛合起来 把两只眼闭上 眼睛合上 把双眼闭起来 双眼合上 眼睛闭起来 合起双眼 眼睛合一下 闭住眼睛 把两眼合起来 闭上两只眼睛 合一下眼睛 合上你的眼睛 眼皮合上 眼睛闭上 眼睛闭合
睁大眼 眼睛睁大 把眼睛睁大 眼睛瞪大 瞪眼 瞪一下眼睛 瞪大眼睛 睁大双眼 把双眼睁大 瞪大眼 睁大眼睛 把两只眼睛睁大 双眼睁大 双眼瞪大 眼睛睁大一下 睁大一下眼睛 眼睛张大 使双眼睁大 把眼睁大
眯眼 眯一下眼睛 眯眼睛 把眼睛眯起来 双眼眯起来 眯眯眼 眯起眼 眯起眼睛 把眼眯起来 眯起两只眼 眼睛眯着 眯起双眼 眯起眼来 眼睛眯起来 双眼眯一眯 眯眯眼睛 眯一下眼 眼睛眯一下 双眼眯起 眯一眯眼睛 眯下眼睛
眨眼 眨眼睛 眨眨眼 眨眨眼睛 眨一眨眼 眨一下眼睛 眨个眼 眨个眼睛 双眼眨一下 双眼眨一眨 眨下眼 眨下眼睛 眨个眼给我看 两只眼睛眨一下 眼睛眨一下 眼睛眨一眨 眨动一下双眼 眨一下双眼 眨一次眼睛 眨一眨双眼 两眼眨一下
悲伤眉 做个八字眉 做出八字眉 眉头抬起眉尾压低 内眉抬高外眉下压 内眉抬起外眉压低 眉头上扬眉尾下垂 眉头抬高眉尾下压 眉毛做成八字形
轻微微笑 淡淡一笑 微微一笑 浅笑 轻笑一下 嘴角微微上扬 笑得淡一点 笑得浅一点 浅浅地笑 露出淡淡的笑容 笑得轻一些 微笑幅度小一点 笑容浅一点 稍微笑一笑
明显微笑 笑得明显点 笑容明显些 笑得灿烂一点 嘴角明显抬高 来个大大的微笑 笑得更明显一些 露出灿烂的笑容
明显皱眉 眉头紧皱 紧皱眉头 眉头皱紧 把眉毛皱紧 使劲皱眉头 皱眉皱得明显一点
最大闭眼 闭紧眼睛 把双眼闭紧 紧闭双眼 眼睛闭紧 完全闭上双眼 紧紧闭上眼睛 双眼闭紧 眼睛全闭上 紧闭眼睛 眼睛彻底闭合
最大睁大眼 把眼睛睁到最大 眼睛睁到最大 把双眼瞪到最大 眼睛睁到最开
"""
SIDED = """
抬{}眉 抬起{眉} {眉}抬一下 抬一下{眉} 扬起{眉} 挑起{眉} 挑一下{眉} {眉}挑一下 {眉}挑一挑 把{眉}扬起来 把{眉}抬起来 把{眉}往上抬 {眉}上扬 抬高{眉} 把{眉}向上挑 挑下{眉} 把{眉}抬高 把{眉}提起来 让{眉}扬起来 {眉}往上提一下 挑一挑{眉} {眉}朝上抬一抬 将{眉}抬高 扬一下{眉} 只抬{眉}
皱{}眉 皱一下{眉} 皱起{眉} 皱皱{眉} {眉}往下压 只皱{眉} 把{眉}皱起来 {眉}皱一下
闭上{}眼 合上{眼} 闭上{眼} 只闭{眼} 把{眼}闭上 {眼}合上 让{眼}合起来 闭一下{眼} 合一下{眼} {眼}闭起来 把{眼}合上 把{眼}合起来 {眼}闭上 闭住{眼} {眼}合起来 把{眼}闭起来 合起{眼} 闭{眼} {眼}闭一下 把{眼}给合上
最大闭上{}眼 闭紧{眼} 紧闭{眼} {眼}闭紧 把{眼}闭紧 把{眼}全部闭上
睁大{}眼 睁大{眼} 瞪大{眼} 把{眼}睁大 {眼}睁大 {眼}张大 {眼}瞪大 把{眼}瞪大 让{眼}睁大 {眼}睁大一下 把{眼}给睁大 单独睁大{眼}
眯起{}眼 眯起{眼} 把{眼}眯起来 {眼}眯一下 眯一下{眼} {眼}眯起 {眼}眯起来 只眯{眼} 眯眯{眼} 眯着{眼} 眯一眯{眼} 将{眼}眯起
眨一下{}眼 眨{眼} 眨下{眼} 眨一下{眼} 眨一眨{眼} 眨眨{眼} {眼}眨一眨 {眼}眨眨 让{眼}眨一下 用{眼}眨个眼 用{眼}眨一眨 {眼}眨一下 把{眼}眨一下 眨一次{眼} {眼}眨一次 只眨{眼} 眨个{眼} {眼}眨眼 {眼}做个眨眼动作
{}侧微笑 {嘴}上扬 抬一下{嘴} 提起{嘴} 把{嘴}抬高 {嘴}往上抬 把{嘴}向上提 {嘴}上翘 {嘴}往上扬 把{嘴}往上扬 扬起{嘴} 只用{}边微笑 翘起{嘴}
"""
PRE = '|请|请你|你|请您|帮忙|帮我|麻烦|麻烦你|劳驾|来|来吧|试试|试着|现在|你现在|给我|请给我|给咱|给大家|给我们|能|能否|你能|可以|能不能|你能不能|你可以|可不可以|能给我|能帮我|让我看看你|看着我|听我的|机器人|小助手|我想让你|我想看你|我要你|请试着|我希望你|请帮忙|请试一下|麻烦您|来试试|麻烦给我|可以请你'.split(
    '|'
)
POST = '|吧|吗|嘛|呗|呀|啦|哦|呢|一下|给我看|给大家看看|好吗|好不好|可以吗|行吗|行不行|给我看看|好么|一下吧|试试看|怎么样|好嘛|就好|试试吧|行不|看看|一下好吗|可以不'.split(
    '|'
)
INTENSITY = {
    '轻微': '轻微 稍微 轻轻 轻点 稍稍 轻轻地 小幅度 略微 略 微微 稍微地 幅度小一点地 轻柔地 轻轻的 稍稍地 小幅'.split(),
    '明显': '明显 用力 很用力 使劲 大幅度 大幅 明显地 用力地 重重地 明显的 很明显地'.split(),
    '最大': '最大幅度 彻底 完全 全力 最大程度 尽全力 用最大的幅度 极限幅度 完全地'.split(),
    '普通': '正常 普通 正常地 正常幅度 以普通力度'.split(),
}
TONE = {
    '温柔': '温柔 温和 柔和 温柔地 温暖地 温柔的'.split(),
    '调皮': '调皮 俏皮 淘气 调皮地 俏皮地'.split(),
    '愤怒': '愤怒 生气 气愤 愤怒地 生气地'.split(),
    '伤感': '伤感 难过 悲伤 伤心 伤感地 难过地'.split(),
}
NEG = """
今天天气怎么样 几点了 帮我开灯 你叫什么名字 我饿了 谢谢 你好 哇哈哈哈哈 我很开心 睡了吗 你是谁 讲个故事 笑话来一个 讲笑话 你笑死我了 眼睛有点干 眼睛好痛 我的眉毛 眉毛真好看 微笑服务 眼睛 你太搞笑了 你的笑容很好看 眼皮怎么跳 眼泪流下来 说句话 吃饭了吗 我想买眼药水 去散步吧 我眼睛睁不开 我也喜欢笑 你笑起来好看 左边 右眼 左眉 是吗 干嘛呢 你刚才做什么 今天真冷 给我个建议 早上好 你会什么 你喜欢笑吗 灯灭了 现在几点钟 他在笑 好像笑了 开心点 高兴 认真点 悲伤 表演个表情 做个表情 眼睛这个词
看向左边 转头 转身 点头 摇摇头 歪头 抬起头 挥手 抬手 拍手 看我 看右边 盯着我 下巴张开 皱鼻子 挤鼻子 扁嘴 吐舌头 亲一个 撅起嘴 哭一下 大哭 大笑 哈哈大笑 笑出声 张口 念出来 撇嘴 眨三次眼 闭左眼睁右眼 唱首歌 帮我播放音乐 挤个鬼脸 画眉 描眉毛 揉眼睛 闭嘴 把眼罩取下 大声笑 翻白眼 再来一次 随便动一下 眨两下眼睛 把双手举起来
""".split()
NEG_FRAMES = '听说你会{}|有人让我{}|今天我{}了|他总喜欢{}|妈妈叫我{}|她为什么{}|你刚才是不是在{}|每个人都会{}吗|小朋友正在{}|你刚才{}了吗|你之前{}了|你是不是在{}|会{}吗|人为什么会{}|机器人为什么要{}|有没有人会{}|我喜欢看别人{}|告诉我如何{}|这时候应该{}吗|教我怎么{}|我想学{}|{}有好处吗|{}很好看|{}有什么意义|{}要多久|{}是什么感觉|你觉得{}好看吗|我正在{}|我已经{}了|你看起来想{}|哈哈你在{}|帮我解释{}|她说请你{}|能跟我说说{}吗|不要{}|别{}|如果要{}|{}的英文怎么说|不需要{}|禁止{}|你能不能别{}|不能{}|我没有要求你{}|我在想{}的事'.split(
    '|'
)


def read_cases(path):
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line and not line.startswith('#'):
            yield tuple(line.split('\t'))


def phrases():
    for row in PHRASES.strip().splitlines():
        target, *choices = row.split()
        for raw in choices:
            yield raw, target
    for row in SIDED.strip().splitlines():
        target, *choices = row.split()
        for side in ('左', '右'):
            for raw in choices:
                for desc in ['', '边的', '边', '侧', '侧的', '边那只', '边那条']:
                    if '只' in desc and '{眼}' not in raw or '条' in desc and '{眉}' not in raw:
                        continue
                    for long in [False, True]:
                        eye = side + desc + ('眼睛' if long else '眼')
                        brow = side + desc + ('眉毛' if long else '眉')
                        source = (
                            raw.replace('{眼}', eye)
                            .replace('{眉}', brow)
                            .replace('{嘴}', side + desc + '嘴角')
                        )
                        yield source.format(side), target.format(side)


def exclusions(path):
    blocked = set()
    for raw, _ in read_cases(path):
        blocked.add(raw)
        try:
            clauses = split_commands(raw)
        except ValueError:
            continue
        for c in clauses:
            blocked.add(c.text)
            try:
                blocked.add(check_clause(c.text))
            except ValueError:
                pass
    return blocked


def build(size, seed, extra=None):
    rng = random.Random(seed)
    choose = rng.choice
    blocked = set()
    for name in ('development', 'acceptance', 'challenge', 'extra_checks'):
        blocked.update(exclusions(HERE / (name + '.tsv')))
    pairs = {}

    def add(raw, target):
        if raw in blocked or parse_fast_face(raw) is not None:
            return
        if raw in pairs and pairs[raw] != target:
            raise ValueError(f'Conflicting annotation: {raw} {target} vs {pairs[raw]}')
        pairs[raw] = target

    vocab = list(dict.fromkeys(phrases()))
    shared = [(x, y) for x, y in vocab if not ('左' in x or '右' in x)]
    for raw, target in vocab:
        add(raw, target)
    for raw in NEG:
        add(raw, REJECT)
    if extra:
        # Include reviewed teacher phrases with varied polite speech and
        # demonstrative frames. Never change their semantic parameters.
        for raw, target in read_cases(extra):
            add(raw, target)
            if target != REJECT:
                for _ in range(5):
                    add(choose(PRE) + raw + choose(POST[:8]), target)
        for _ in range(800):
            raw, target = choose(vocab)
            add(
                choose(['给我看看你', '让我看看你', '我想看你'])
                + raw
                + choose(['的样子', '是什么样子', '的效果', '给大家看看']),
                target,
            )
    for _ in range(size * 4):
        if len(pairs) >= size:
            break
        raw, target = choose(shared if rng.random() < 0.48 else vocab)
        before, after = choose(PRE), choose(POST)
        if rng.random() < 0.21:
            if rng.random() < 0.55:
                add(choose(NEG_FRAMES).format(raw), REJECT)
            else:
                add(before + choose(NEG) + after, REJECT)
            continue
        if rng.random() < 0.38 or raw.endswith(('一下', '一笑', '看看', '吧')) and after == '一下':
            after = ''
        if rng.random() < 0.32:
            before = ''
        if rng.random() < 0.32:
            raw = re.sub(r'(?<=[把将让])(?:眼睛|眉毛|嘴角)', r'你的\g<0>', raw, count=1)
        tone = choose(list(TONE)) if rng.random() < 0.24 else ''
        degree = ''
        modified = target.startswith(('明显', '轻微', '最大'))
        if not modified and rng.random() < 0.38:
            degree = choose(['轻微', '轻微', '明显', '最大', '普通'])
            if degree == '轻微' and rng.random() < 0.26:
                raw += choose(['一点点', '一点', '一些', '点儿', '一丢丢', '点', '些'])
            else:
                word = choose(INTENSITY[degree])
                if word == '轻微' and raw.startswith('笑'):
                    word = '轻轻'
                if rng.random() < 0.4 and raw.startswith(('把', '让', '将')):
                    raw = re.sub(r'(眼睛|眉毛|嘴角|眼|眉)', r'\1' + word, raw, count=1)
                else:
                    raw = word + raw
            target = degree + target
        if tone:
            modifier = choose(TONE[tone])
            if raw in ('微笑', '笑容', '笑脸', '笑') and rng.random() < 0.5:
                raw = choose(['露出一个', '给个', '来个']) + modifier.rstrip('地的') + '的' + raw
            else:
                raw = modifier + raw
            target = tone + target
        if '微笑' in target and rng.random() < 0.3:
            raw = choose(['对我', '冲着我', '冲我', '向我', '对着我']) + raw
        add(before + raw + after, target)
    if len(pairs) < size:
        raise ValueError('Not enough unique examples')
    for label in set(pairs.values()) - {REJECT}:
        plan = parse_fast_face(label)
        if not plan or len(plan['actions']) != 1:
            raise ValueError(label)
    rows = list(pairs.items())
    rng.shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--size', type=int, default=14000)
    p.add_argument('--seed', type=int, default=132)
    p.add_argument('--extra', type=Path, help='Optional reviewed additional TSV examples')
    args = p.parse_args()
    rows = build(args.size, args.seed, args.extra)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        for raw, label in rows:
            f.write(f'{raw}\t{label}\n')
    print(
        json.dumps(
            dict(
                rows=len(rows),
                labels=len(set(y for _, y in rows)),
                negative=sum(y == REJECT for _, y in rows),
                seed=args.seed,
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == '__main__':
    main()
