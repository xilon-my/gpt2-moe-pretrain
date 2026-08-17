#!/usr/bin/env python3
"""
M4: 固定 prompt 对比不同 checkpoint 的生成质量演进。

Usage:
    python generate.py --ckpt runs/main/checkpoint-500 --prompts prompts.txt
    python generate.py --ckpt runs/main/checkpoint-5000   # default prompt list
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import (
    MixtralConfig,
    MixtralForCausalLM,
    GPT2TokenizerFast,
    GenerationConfig,
)

DEFAULT_PROMPTS = [
    "Once upon a time,",
    "The history of the Roman Empire",
    "In a surprising turn of events,",
    "The scientist carefully examined the data and concluded that",
    "Artificial intelligence has the potential to",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompts", default=None, help="file, one prompt per line")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = MixtralConfig.from_pretrained(args.ckpt)
    cfg.output_router_logits = False  # 生成时关闭 aux loss（自回归 token 长度变化会触发 load_balancing_loss 尺寸 bug）
    model = MixtralForCausalLM.from_pretrained(args.ckpt, config=cfg)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tok = GPT2TokenizerFast.from_pretrained("gpt2", use_fast=True)

    if args.prompts:
        prompts = [p.rstrip("\n") for p in Path(args.prompts).read_text().splitlines() if p.strip()]
    else:
        prompts = DEFAULT_PROMPTS

    gen = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        pad_token_id=50256,
        eos_token_id=50256,
    )

    print(f"=== checkpoint: {args.ckpt} ===")
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, generation_config=gen)
        text = tok.decode(out[0], skip_special_tokens=True)
        print(f"\n--- PROMPT: {p!r}")
        print(text)
        print()


if __name__ == "__main__":
    main()
