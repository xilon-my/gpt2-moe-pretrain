#!/usr/bin/env python3
"""
M2/M3: GPT-2 tokenizer + modern LLaMA-style 8-Expert/top-2 MoE pretraining.

Model: MixtralConfig
  hidden 768, 36 layers, 12 heads (head_dim 64), 4 KV heads (GQA),
  expert intermediate 1024, 8 experts / top-2, seq 2048, vocab 50304 (pad), weight tying.
  => total ~774M / active ~265M

Training: bf16 mixed precision, fp32 AdamW, warmup + cosine (anneal to 10%),
gradient checkpointing, checkpoint every ~1B tokens.

Smoke test:  --smoke  uses TinyStories + few steps.
Main run:    python train.py --data-dir out --out-dir runs/main
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from transformers import (
    MixtralConfig,
    MixtralForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from transformers import GPT2TokenizerFast


def _patch_hf_mirror_pagination():
    """hf-mirror 反向代理透传了 huggingface.co 的分页 next 链接，直连不通。

    将 huggingface_hub.paginate 跟随的 next 链接 host 重写为 hf-mirror.com。
    大型数据集 streaming（FineWeb-Edu）必需；TinyStories 小 repo 不触发分页。
    """
    import huggingface_hub.utils._pagination as _pg

    _orig = _pg._get_next_page

    def _mirror_next(response):
        url = _orig(response)
        if url and "huggingface.co" in url:
            url = url.replace("https://huggingface.co", "https://hf-mirror.com")
        return url

    _pg._get_next_page = _mirror_next


_patch_hf_mirror_pagination()

VOCAB = 50304
SEQ = 2048


def build_config(args) -> MixtralConfig:
    return MixtralConfig(
        vocab_size=VOCAB,
        hidden_size=768,
        intermediate_size=1024,          # per-expert FFN intermediate
        num_hidden_layers=36,
        num_attention_heads=12,
        num_key_value_heads=4,           # GQA
        head_dim=64,
        num_local_experts=8,
        num_experts_per_tok=2,
        router_aux_loss_coef=args.aux_coef,
        router_jitter_noise=args.jitter,   # 0.01-0.1 可加探索打破 top-2 锁死
        output_router_logits=True,
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        _attn_implementation="sdpa",
    )


class MoETrainer(Trainer):
    """在 compute_loss 中追加 router z-loss，并在 logging 时输出每层 live 专家 probe。"""

    def __init__(self, z_coef=0.0, probe_every=500, **kw):
        super().__init__(**kw)
        self.z_coef = z_coef
        self.probe_every = probe_every
        self._last_router_logits = None
        self._last_aux = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        if self.z_coef > 0 and outputs.router_logits is not None:
            # z-loss: 逐层 mean(logsumexp(logits)^2)，抑制 router logits 涨到锁死
            z = sum(torch.logsumexp(r.float(), dim=-1).square().mean()
                    for r in outputs.router_logits)
            loss = loss + self.z_coef * z
        self._last_router_logits = outputs.router_logits
        self._last_aux = getattr(outputs, "aux_loss", None)
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=0.0):
        super().log(logs, start_time)
        if (self._last_router_logits is not None
                and self.state.global_step % self.probe_every == 0):
            live, maxf = [], []
            for rl in self._last_router_logits:
                rl = rl.detach()
                top2 = torch.topk(rl, 2).indices
                cnt = torch.bincount(top2.flatten(), minlength=rl.shape[-1]).float()
                frac = cnt / cnt.sum()
                live.append((frac > 0.01).sum().item())
                maxf.append(frac.max().item())
            print(f"[probe] step {self.state.global_step}: "
                  f"live_experts={sum(live)/len(live):.1f}/8 "
                  f"max_fraction={sum(maxf)/len(maxf):.2f}", flush=True)


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    # active params ≈ non-expert params + 2/8 of expert params
    non_exp = sum(p.numel() for name, p in model.named_parameters()
                  if "experts" not in name)
    exp_all = total - non_exp
    return total, non_exp + exp_all * 2 // 8


def build_dataset(args):
    import numpy as np
    import torch as th
    from torch.utils.data import Dataset

    class TokenBin(Dataset):
        def __init__(self, path, seq=SEQ):
            self.seq = seq
            self.arr = np.memmap(path, dtype=np.uint16, mode="r")
            self.n_blocks = len(self.arr) // seq
            if self.n_blocks == 0:
                raise RuntimeError(f"{path}: not enough tokens for seq {seq}")
            print(f"  {path}: {len(self.arr)} tokens -> {self.n_blocks} blocks")

        def __len__(self):
            return self.n_blocks

        def __getitem__(self, i):
            a = self.arr[i * self.seq:(i + 1) * self.seq].astype(np.int64)
            x = th.from_numpy(a)
            return {"input_ids": x[:-1], "labels": x[1:]}

    if args.smoke:
        # TinyStories via HF streaming, tiny tokenized slice
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        toks = []
        enc = GPT2TokenizerFast.from_pretrained("gpt2", use_fast=True)
        for s in ds.take(args.smoke_samples or 2000):
            toks.extend(enc(s["text"], add_special_tokens=False)["input_ids"])
            if len(toks) > (args.smoke_tokens or 4_000_000):
                break
        arr = np.asarray(toks, dtype=np.uint16)
        Path(args.data_dir).mkdir(parents=True, exist_ok=True)
        arr[:len(arr) - len(arr) % SEQ].tofile(Path(args.data_dir) / "train.bin")
        return TokenBin(Path(args.data_dir) / "train.bin"), None

    train_ds = TokenBin(Path(args.data_dir) / "train.bin")
    val_path = Path(args.data_dir) / "val.bin"
    val_ds = TokenBin(val_path) if val_path.exists() else None
    return train_ds, val_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="out")
    ap.add_argument("--out-dir", default="runs/main")
    ap.add_argument("--smoke", action="store_true", help="TinyStories quick smoke")
    ap.add_argument("--smoke-samples", type=int, default=2000)
    ap.add_argument("--smoke-tokens", type=int, default=4_000_000)
    ap.add_argument("--steps", type=int, default=None, help="override max_steps")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--aux-coef", type=float, default=0.01, help="router aux loss coef")
    ap.add_argument("--z-coef", type=float, default=0.0, help="router z-loss coef (needs MoETrainer)")
    ap.add_argument("--jitter", type=float, default=0.0, help="router jitter noise")
    ap.add_argument("--probe-every", type=int, default=500, help="probe expert utilization every N steps")
    ap.add_argument("--save-every", type=int, default=None, help="override save_steps (small runs)")
    ap.add_argument("--resume-from", default=None, help="load model weights from checkpoint (fresh optimizer)")
    ap.add_argument("--lr", type=float, default=None, help="override learning rate")
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = build_config(args)
    if args.resume_from:
        model = MixtralForCausalLM.from_pretrained(args.resume_from, config=cfg)
        print(f"loaded weights from {args.resume_from}")
    else:
        model = MixtralForCausalLM(cfg)
    total, active = count_params(model)
    print(f"params: total={total/1e6:.1f}M active={active/1e6:.1f}M")

    n_gpu = torch.cuda.device_count()
    device_batch = 2 if args.smoke else 8
    grad_accum = 16 if args.smoke else 8
    bs = device_batch * grad_accum * n_gpu
    seq_tokens = bs * SEQ
    if args.smoke:
        max_steps = args.steps or 1000
        total_tokens = seq_tokens * max_steps
        lr = 3e-4
        warmup = 100
        ckpt_every = 200
    else:
        # ~5B tokens main run
        max_steps = args.steps or int(5_000_000_000 // seq_tokens)
        total_tokens = seq_tokens * max_steps
        lr = 3e-4
        warmup = 500
        ckpt_every = int(1_000_000_000 // seq_tokens)  # ~every 1B tokens
    if args.lr:
        lr = args.lr
    print(f"batch={device_batch} x grad_accum={grad_accum} x gpu={n_gpu} = {bs}, "
          f"seq_tokens/step={seq_tokens}, max_steps={max_steps}, "
          f"total_tokens={total_tokens/1e9:.2f}B, ckpt_every={ckpt_every}")

    train_ds, val_ds = build_dataset(args)
    tok = GPT2TokenizerFast.from_pretrained("gpt2", use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # GPT-2 无 pad token，colator pad 需要
    collator = DataCollatorForLanguageModeling(
        tokenizer=tok,
        mlm=False,
        pad_to_multiple_of=8,
    )

    targs = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=device_batch,
        gradient_accumulation_steps=grad_accum,
        max_steps=max_steps,
        learning_rate=lr,
        warmup_steps=warmup,
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        fp16=False,
        gradient_checkpointing=True,
        logging_steps=10,
        log_level="info",
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=1000,  # 每 ~0.13B tokens 评估 val loss（README 验收需要 val 曲线）
        save_steps=args.save_every or ckpt_every,
        save_total_limit=1 if args.save_every else 3,  # 小 run 只留最终 ckpt
        seed=0,
        dataloader_num_workers=4,
        optim="adamw_torch",
        report_to=[],
    )
    trainer = MoETrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        z_coef=args.z_coef,
        probe_every=args.probe_every,
    )
    # report real tokens/s at start
    def log_step(logs):
        pass
    trainer.train()


if __name__ == "__main__":
    main()
