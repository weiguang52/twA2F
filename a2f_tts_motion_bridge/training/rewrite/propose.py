"""Optional offline teacher for Chinese paraphrase candidates.

Never used by the service or treated as an automatic gold label. The submitted
training additions are a small curated TSV, reproducible without the teacher.
"""

import argparse
import json
from pathlib import Path
import time

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(132)
    tok = AutoTokenizer.from_pretrained(str(args.base), padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.base),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        device_map={'': args.device},
        dtype=torch.bfloat16,
    ).eval()
    targets = (
        '微笑 皱眉 抬眉 闭眼 眯眼 睁大眼 眨眼 抬左眉 眨一下右眼 右侧微笑 闭上左眼 眯起右眼 '
        '睁大左眼 抬右眉 眨一下左眼 轻微微笑 明显皱眉 最大闭眼 温柔微笑 调皮眨一下右眼 '
        '轻微抬眉 轻微眯眼 愤怒皱眉 轻微闭眼'
    ).split()
    messages = []
    for target in targets:
        messages.append(
            (
                target,
                f'用户正在用中文口语吩咐一个有眼睑、眉毛和嘴角的机器人做表情。'
                f'写10种与“{target}”含义完全相同的日常说法，尽量真实多样、像实际对话或语音识别的转写。'
                '只做这一个动作，左右、强度和语气不变，不加时间、顺序、否定、次数、其他部位或故事。'
                '不要重复原句。每行一个中文指令，不要编号或标点，不解释。',
            )
        )
    for subject in ['朋友微笑', '婴儿闭眼', '人为什么眨眼', '皱眉习惯', '眯着眼睛', '眉眼画法']:
        messages.append(
            (
                '拒绝',
                f'写10句关于“{subject}”的口语化聊天或提问。'
                '每句话都要包含相关人脸动作或部位，但绝对不是给机器人的表情动作指令。'
                '每行一句，简短自然，不用编号、引号或解释。',
            )
        )
    step = 4
    with args.output.open('x', encoding='utf-8') as f:
        for i in range(0, len(messages), step):
            batch = messages[i : i + step]
            prompts = [
                tok.apply_chat_template(
                    [{'role': 'user', 'content': message}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for _, message in batch
            ]
            inputs = tok(prompts, return_tensors='pt', padding=True).to(model.device)
            start = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=240,
                    do_sample=True,
                    temperature=0.78,
                    top_p=0.92,
                    top_k=30,
                    pad_token_id=tok.pad_token_id,
                )
            for (label, _), text in zip(
                batch, tok.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            ):
                f.write(json.dumps([label, text], ensure_ascii=False) + '\n')
                f.flush()
            print(i + len(batch), 'of', len(messages), 'in', round(time.perf_counter() - start, 2), 's')


if __name__ == '__main__':
    main()
