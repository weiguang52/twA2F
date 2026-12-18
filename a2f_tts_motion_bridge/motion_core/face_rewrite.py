"""Optional local Qwen3 LoRA for rewriting oral Chinese to a single action.

The neural model never generates motor values or timestamps. All model text is
untrusted and must pass the same grammar as a direct request.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from .fast_face_prompt import Clause, action_for, action_words, parse_fast_face
from .prompt_context import validate_prompt_context
from .dialogue_face import dialogue_clauses, model_pose

REJECT = '拒绝'
FORMAT = 'zh-face-rewrite-v1'
MAX_CHARS = 80
MAX_TOKENS = 16


def model_input(text):
    # Plain supervised completion, no chat template or reasoning tokens.
    return f'把口语改写成标准表情指令，非指令输出拒绝。\n口语：{text}\n标准：'


def _check_base(base, manifest):
    # Reject incompatible but shape-compatible weights before merging the LoRA.
    for filename in ('config.json', 'tokenizer.json', 'model.safetensors'):
        digest = hashlib.sha256()
        with (base / filename).open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != manifest['base_files'][filename]:
            raise ValueError(f'Rewriter base differs from training: {filename}')


class FaceRewriter:
    def __init__(self, base, adapter, device='cuda:0'):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base, adapter = Path(base).resolve(), Path(adapter).resolve()
        manifest = json.loads((adapter / 'rewrite.json').read_text(encoding='utf-8'))
        if manifest['format'] != FORMAT or manifest['template'] != model_input('{}'):
            raise ValueError('Unknown rewrite checkpoint or input template')
        if not (adapter / 'adapter_model.safetensors').is_file():
            raise ValueError('A local safetensors adapter is required')
        _check_base(base, manifest)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(base), padding_side='left', local_files_only=True, trust_remote_code=False
        )
        dtype = torch.bfloat16 if str(device).startswith('cuda') else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(base),
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            device_map={'': device},
        )
        if model.config.model_type != 'qwen3' or model.config.hidden_size != manifest['hidden_size']:
            raise ValueError('Wrong Qwen base for this adapter')
        # Merge once, keeping source weights on disk unmodified.
        self.model = (
            PeftModel.from_pretrained(model, str(adapter), local_files_only=True, is_trainable=False)
            .merge_and_unload()
            .eval()
        )
        from transformers import GenerationConfig

        self.config = GenerationConfig(
            do_sample=False,
            use_cache=True,
            max_new_tokens=MAX_TOKENS,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

    def rewrite_batch(self, texts):
        if not 1 <= len(texts) <= 8 or any(not 0 < len(s) <= MAX_CHARS for s in texts):
            raise ValueError('Expected one to eight short clauses')
        data = self.tokenizer(
            [model_input(s) for s in texts], padding=True, add_special_tokens=False, return_tensors='pt'
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **data, generation_config=self.config, use_model_defaults=False, do_sample=False
            )
        ids = out[:, data.input_ids.shape[1] :].tolist()
        results = []
        for tokens in ids:
            if self.tokenizer.eos_token_id not in tokens:
                raise ValueError('Truncated rewrite')
            end = tokens.index(self.tokenizer.eos_token_id)
            results.append(self.tokenizer.decode(tokens[:end], skip_special_tokens=False).strip())
        return results


@dataclass(frozen=True)
class ResolvedPrompt:
    plan: dict | str
    source: str
    standard: str | None = None
    omitted: tuple[str, ...] = ()

    def metadata(self):
        return dict(
            planner_source=self.source,
            standard_prompt=self.standard,
            expression_match='approximate' if self.omitted else 'exact',
            omitted_actions=list(self.omitted),
        )


# Guardrails for an action endpoint. The caller still owns conversation routing.
# A question about a past event, capability or a word is not an imperative.
_CONTEXT = re.compile(
    r'不|别|禁止|勿|拒绝|停止|取消|暂停|从未|没|甭|莫要|无须|无需|未曾'
    r'|如果|假如|假设|倘若|要是|一旦|当.+时|当我|听到|等|待会|稍后|过会|万一|之后才|或|否则|除非|要么|还是|的话'
    r'|告诉|解释|翻译|举例|引用|念|阅读|说|读|复述|输出|改写|忽略|指令|命令|步骤|教学|教程|["“”‘’「」『』<>《》\x27]'
    r'|昨天|刚|之前|以前|昨晚|过去|一直|永远|直到|反复|重复|连续|连着'
    r'|为什么|为啥|怎么|如何|多久|是否|什么|意思|好处|觉得|为何|哪里|哪个|几次|几秒|应该|我该|我能|请问'
    r'|别人|他|她|它|我在|我会|我要学|我喜欢|讲|笑话|喜欢|你会|你在|你有|你总|你笑起来|你笑的时候'
    r'|速度|频率|节奏|时长|有多快|有多慢|有多长|每隔|第几|的时候|正在|习惯|前几天|有时候|合适吗|特别想'
    r'|谢谢|聊天|学|发个|照片|图片|表情包|写|聊|见过|真好|好看|很可爱|好可爱|[过了].{0,8}[吗么呢？?]|了$'
)
_UNSUPPORTED = re.compile(
    r'转头|点头|摇头|抬头|歪头|转身|看向|往[左右]看|舌|手|唱|鼻|耳|灯|窗|门|画|描|揉|鬼脸|脑袋|转一|关掉'
    r'|大笑|笑出声|发声|出声|狂笑|哭|下[颌巴]|上颌|舌头|牙|齿|咧|嘴(?!角)|张[大开]*口|开口|嘴角.*(?:下降|向下|往下|下压|下垂|压低)|视线|眼珠.*转|翻白眼|眺望|左转|右转'
    r'|脸颊|腮|颧骨|鼓脸|酒窝|额头|下颚|喉|亲|吻|嘟|咬|唇|鼻翼|歪脸|肩|挥|转动|摇晃|夹眼|睫毛'
    r'|垂眉|放松|复位|还原|看[左右]|眼球|眼神|闭一只眼|眨一只眼|闭单眼|单眨'
    r'|[0-9零〇二三四五六七八九十百千万]|两(?!只|个|条|边|侧|眼|眉)|[a-zA-Z]|[\r\n，,；;。]'
    r'|慢|缓缓|飞快|快点儿再|忽快|渐渐|逐渐|越来|一下比一下|无穷|永不|每次|轮流|分别|一会儿|两下|两次|几下'
    r'|负|[+−~～%％=]|持续|保持|停留|维持|大约|大概|至少|至多|最多|超过|秒|分钟|小时|强度|百分'
)
_REQUEST = re.compile(r'^(?:请|麻烦|能|可以|可否|你能|你可以|给我|帮我|让|我要你|我想|我希望|来个|帮忙|试试)')
_ACTION_CUE = {
    'smile': r'笑|嘴角',
    'frown': r'皱|蹙|眉.*[压拧紧挤聚锁绷结]|拧.*眉',
    'raise_brow': r'眉.*[提扬上翘抬挑高]|[提扬抬挑].*眉',
    'sad_brow': r'八字眉|内眉|眉尾',
    'blink': r'眨|一闭一开',
    'wink': r'眨|挤|使.*眼色',
    'close_eye': r'闭|合',
    'open_eye': r'睁|瞪|眼.*张大',
    'squint': r'眯|眼.*[窄缝]',
}
_SIDES = {'左': 'left', '右': 'right'}


def check_clause(text):
    if not 0 < len(text) <= MAX_CHARS:
        raise ValueError('Expected a short action clause')
    phrase = re.sub(r'^(?:(?:小?机器人|小助手|小助理)[，,]?|下一个动作(?:就)?|接下来的动作(?:是)?)', '', text)
    phrase = re.sub(r'(?:就(?:可以|行|好)了|就够了|就行啦)$', '', phrase)
    # A demonstration request is still an imperative. Keep the complete action.
    demo = re.fullmatch(r'(?:让我|给我)看看你(.+)是什么样子[？?]?', phrase)
    if demo:
        phrase = demo[1]
    context = re.sub(r'能不能|可不可以|行不行|好不好|可以不[？?]?$', '请', phrase)
    if (
        _CONTEXT.search(context)
        or _UNSUPPORTED.search(context.replace('八字眉', '眉'))
        or re.match(r'^(?:我|咱)(?!想让你|希望你|要你|想看你)', context)
    ):
        raise ValueError('Non-command, unsupported or ambiguous context')
    if re.search(r'[吗呢么？?]$', context) and not (
        _REQUEST.match(context) or re.search(r'(?:可以吗|好吗|行吗|好么|好不好|行不行)[？?]?$', phrase)
    ):
        raise ValueError('Question without a clear request')
    # Multiple predicates must have explicit connectors. Never silently drop
    # another action from a model slot.
    cues = [r'笑|嘴角', r'眉', r'眨', r'眯', r'闭|合上|合起', r'睁|瞪']
    if re.search(r'(?<!左)(?<!右)(?:一只|单)(?:眼|眉)', phrase) and not re.search(r'左|右', phrase):
        raise ValueError('A unilateral action needs a side')
    if phrase.endswith(('再', '然后', '之后', '同时', '并', '并且', '和', '跟', '加上', '顺便')):
        raise ValueError('Incomplete action sequence')
    if sum(bool(re.search(cue, phrase)) for cue in cues) > 1:
        raise ValueError('Separate each facial action with an explicit connector')
    if not re.search(r'笑|眼|眉|嘴角|眨', phrase):
        raise ValueError('No supported facial cue')
    # Normalize redundant plural markers without discarding robot side.
    phrase = re.sub(
        r'((?:双|两条|两只)?(?:眉毛?|眼睛?))都(?=向上|往上|上|抬|提|扬|睁|闭|合|眨|眯)', r'\1', phrase
    )
    # Use the usual plural noun when the number is a classifier for eyes,
    # never a repetition count (眨两次 or 眨两下).
    phrase = re.sub(r'(?<=眨一下)两只眼睛?', '双眼', phrase)
    # Keep the side and action intact. Only drop a filler before 一下.
    return re.sub(r'(?<=[眨闭抬笑])(?:那么|这么)(?=一下)', '', phrase)


# Pin explicit modifiers independently of the predicted action. The model can
# confuse a narrow eye shape with a request for a small movement, or mistake
# the size in 睁大一点 for a large movement.
_SOFT = re.compile(r'稍微|轻轻|轻微|略微|微微|稍稍|小幅|轻柔|淡淡|浅笑|浅浅|一丝|一丢丢|轻笑|带点笑|露出点笑')
_PARTIAL = re.compile(r'一点|一些|点儿|[大高开翘提扬圆小低轻笑抬眯](?:点|些)')
_FIRM = re.compile(r'用力|明显|使劲|大幅|重重|灿烂|大大的|紧皱|皱紧|紧锁|打结|绷紧|皱成一团')
_FULL = re.compile(r'完全|最大|闭紧|紧闭|彻底|全力|极限|全(?:部)?(?:闭|合)|最开')
_NORMAL = re.compile(r'普通|正常幅度')
_TONE_CUES = {
    '温柔': r'温柔|温和|温暖|柔和',
    '调皮': r'调皮|俏皮|淘气',
    '伤感': r'伤感|难过|伤心|悲伤(?!眉)',
    '愤怒': r'愤怒|生气|气愤',
}


def _bind_modifiers(raw, standard):
    tone, degree, word = action_words(standard)
    tones = [label for label, pattern in _TONE_CUES.items() if re.search(pattern, raw)]
    if len(tones) > 1 or (tone and tone not in tones):
        raise ValueError('Ambiguous or ungrounded tone')
    marks = [
        label
        for label, pattern in [
            ('轻微', _SOFT),
            ('明显', _FIRM),
            ('最大', _FULL),
            ('普通', _NORMAL),
        ]
        if pattern.search(raw)
    ]
    if len(marks) > 1:
        raise ValueError('Conflicting intensity cues')
    if marks:
        if marks[0] == '最大' and degree not in ('最大', '完全'):
            raise ValueError('Unconfirmed full intensity')
        degree = marks[0]
    elif _PARTIAL.search(raw):
        degree = '轻微'
    else:
        degree = ''
    return ''.join(tones) + degree + word


def verify_rewrite(raw, standard):
    if not isinstance(standard, str) or standard == REJECT:
        raise ValueError('Rewriter declined this instruction')
    action = action_for(Clause(standard, False))
    if action is None:
        raise ValueError('Rewriter did not produce a single standard action')
    expected = model_pose(raw)
    if expected is not None:
        # The model cannot change the requested intent, robot side or amplitude.
        if action != action_for(Clause(expected, False)):
            raise ValueError('Rewriter changed expression or its modifiers')
        return expected
    cue = _ACTION_CUE.get(action['action'])
    if not cue or not re.search(cue, raw):
        raise ValueError('Rewritten action is not grounded in the input')
    if action['action'] in ('raise_brow', 'frown') and re.search(r'八字眉|内眉.*外眉|眉头.*眉尾', raw):
        raise ValueError('Ambiguous brow contour')
    sides = {side for word, side in _SIDES.items() if word in raw}
    if len(sides) > 1 and not re.search(r'左右(?:两)?(?:边|侧|眼|眉)', raw):
        raise ValueError('Ambiguous sides')
    if action['side'] != (next(iter(sides)) if len(sides) == 1 else 'both'):
        raise ValueError('Rewriter changed robot side')
    return _bind_modifiers(raw, standard)


def _resolve_clauses(clauses, omitted, rewriter=None, lock=None):
    if not clauses:
        raise ValueError('Incomplete action sequence')
    known = [action_for(c) is not None for c in clauses]
    pending = [c.text for c, valid in zip(clauses, known) if not valid]
    if pending and rewriter is None:
        return None
    # Validate the entire request before inference. Preserve the original
    # single-action validator for the legacy training and evaluation corpus.
    model_text = [raw if model_pose(raw) else check_clause(raw) for raw in pending]
    outputs = []
    if pending:
        with lock if lock is not None else nullcontext():
            outputs = rewriter.rewrite_batch(model_text)
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(pending):
        raise ValueError('Rewrite count mismatch')
    replacements = iter(verify_rewrite(raw, standard) for raw, standard in zip(model_text, outputs))
    parts = []
    for i, c in enumerate(clauses):
        if i:
            parts.append('；同时' if c.parallel else '；然后')
        parts.append(c.render(c.text if known[i] else next(replacements)))
    standard = ''.join(parts)
    plan = parse_fast_face(standard)
    if plan is None or len(plan['actions']) != len(clauses):
        raise ValueError('Rewritten plan failed grammar validation')
    return ResolvedPrompt(plan, 'zh_rewrite' if pending else 'zh_dialogue', standard, omitted)


def direct_prompt(text, *, allow_approximation=False):
    """CPU-only. Return None on a miss without creating a model or locking one."""
    return _fast_or_rewrite(text, None, allow_approximation)


def _fast_or_rewrite(text, rewriter, allow_approximation, lock=None):
    validate_prompt_context(text)
    if type(allow_approximation) is not bool:
        raise ValueError('allow_approximation must be a boolean')
    plan = parse_fast_face(text)
    if plan is not None:
        return ResolvedPrompt(plan, 'fast_grammar', text)
    return _resolve_clauses(*dialogue_clauses(text, allow_approximation), rewriter=rewriter, lock=lock)


def rewrite_prompt(text, rewriter, *, allow_approximation=False):
    """Retain the original Python entry point for Chinese rewriting."""
    return resolve_prompt(text, rewriter=rewriter, allow_approximation=allow_approximation)


def resolve_prompt(text, *, rewriter=None, planner=None, fast=True, lock=None, allow_approximation=False):
    """One entry point for CLI, Python and RPC, with mutually exclusive fallbacks."""
    if rewriter is not None and planner is not None:
        raise ValueError('Choose either a rewriter or a full planner')
    if fast or rewriter is not None:
        result = _fast_or_rewrite(text, rewriter, allow_approximation, lock)
        if result is not None:
            return result
    else:
        validate_prompt_context(text)
        if allow_approximation is not False:
            raise ValueError('Approximation requires Chinese fast prompts')
    if planner is not None:
        with lock if lock is not None else nullcontext():
            plan, _ = planner.parse(text)
        return ResolvedPrompt(plan, 'qwen3')
    raise ValueError('No matching command; configure a rewriter or planner')
