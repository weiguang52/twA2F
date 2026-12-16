"""LoRA SFT for local Qwen3-0.6B, assistant completion loss only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .make_pairs import read_cases
from ...motion_core.face_rewrite import FORMAT, MAX_TOKENS, model_input


def encode(pairs, tokenizer):
    def encode_text(x):
        return tokenizer(x, add_special_tokens=False)['input_ids']

    sources = encode_text([model_input(x) for x, _ in pairs])
    labels = encode_text([y for _, y in pairs])
    rows = []
    for src, tgt in zip(sources, labels):
        target = tgt + [tokenizer.eos_token_id]
        if not src or len(target) > MAX_TOKENS:
            raise ValueError('Invalid training example')
        rows.append((src + target[:-1], len(src) - 1, target))
    return rows


def batch_forward(model, rows, pad):
    width = max(len(x) for x, _, _ in rows)
    tokens, masks, targets, indices = [], [], [], []
    for i, (seq, start, label) in enumerate(rows):
        delta = width - len(seq)
        tokens.append(seq + [pad] * delta)
        masks.append([1] * len(seq) + [0] * delta)
        targets.extend(label)
        indices.extend(range(i * width + start, i * width + len(seq)))
    device = model.device
    # Project only supervised positions. Full [B,T,151936] logits waste memory.
    hidden = model(
        input_ids=torch.tensor(tokens, device=device),
        attention_mask=torch.tensor(masks, device=device),
        use_cache=False,
        return_dict=True,
        logits_to_keep=1,
        output_hidden_states=True,
    ).hidden_states[-1]
    selected = hidden.flatten(0, 1).index_select(0, torch.tensor(indices, device=device))
    scores = model.get_output_embeddings()(selected)
    return F.cross_entropy(scores.float(), torch.tensor(targets, device=device))


def train(args):
    if min(args.epochs, args.batch, args.accumulate, args.rank) < 1:
        raise ValueError('Epochs, batch size, accumulation and rank must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires CUDA with bfloat16 support')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This training recipe uses CUDA bfloat16')
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.base), local_files_only=True, trust_remote_code=False
    )
    pairs = list(read_cases(args.data))
    rows = encode(pairs, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.base),
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map={'': args.device},
    )
    config = LoraConfig(
        task_type='CAUSAL_LM',
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    )
    model = get_peft_model(model, config)
    model.train()
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), fused=True, weight_decay=0.01)
    steps = math.ceil(len(rows) / (args.batch * args.accumulate)) * args.epochs
    warmup = min(50, max(2, int(steps * 0.04)))

    def digest(path):
        with path.open('rb') as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
            return h.hexdigest()

    manifest = dict(
        format=FORMAT,
        base_files={
            name: digest(args.base / name)
            for name in ('model.safetensors', 'tokenizer.json', 'config.json')
        },
        template=model_input('{}'),
        hidden_size=model.config.hidden_size,
        rows=len(rows),
        trainable_params=sum(p.numel() for p in trainable),
        sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        **{k: v for k, v in vars(args).items() if k not in ('data', 'base', 'output')},
    )
    print(json.dumps(manifest, ensure_ascii=False))
    step = 0
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        # Length-group locally to reduce padding without sorting the entire dataset.
        for i in range(0, len(rows), args.batch * 10):
            rows[i : i + args.batch * 10] = sorted(rows[i : i + args.batch * 10], key=lambda r: len(r[0]))
        losses = []
        stride = args.batch * args.accumulate
        for i in range(0, len(rows), stride):
            samples = rows[i : i + stride]
            step += 1
            progress = max(0.0, (step - warmup) / max(1, steps - warmup))
            rate = args.lr * min(1.0, step / warmup) * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
            opt.param_groups[0]['lr'] = rate
            opt.zero_grad(set_to_none=True)
            part_loss = 0.0
            for j in range(0, len(samples), args.batch):
                chunk = samples[j : j + args.batch]
                loss = batch_forward(model, chunk, tokenizer.pad_token_id) * (len(chunk) / len(samples))
                loss.backward()
                part_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(part_loss.item())
            if step in (1, 5) or step % 25 == 0 or step == steps:
                print(
                    f'step={step}/{steps} epoch={epoch + 1} loss={sum(losses[-25:]) / len(losses[-25:]):.5f} '
                    f'lr={rate:.2g} sec={time.perf_counter() - t0:.1f} peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f}'
                )
        dest = args.output / f'epoch-{epoch + 1}'
        model.save_pretrained(dest, safe_serialization=True)
        report = dict(
            manifest,
            step=step,
            epoch=epoch + 1,
            loss=sum(losses) / len(losses),
            seconds=time.perf_counter() - t0,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        (dest / 'rewrite.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print('saved', dest, report['loss'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--memory-fraction', type=float, default=0.16)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--accumulate', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--seed', type=int, default=132)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
