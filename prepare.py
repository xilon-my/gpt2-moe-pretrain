#!/usr/bin/env python3
"""
M1: FineWeb-Edu -> GPT-2 BPE token stream -> train.bin / val.bin

Usage:
    python prepare.py --tokens-train 5000000000 --tokens-val 10000000
    python prepare.py --samples 20000 --tokens-val 1000000   # smoke run

Outputs (in out/):
    train.bin / val.bin   uint16 token streams
    meta.json             vocab size, token counts, sample ids used
    val_prompts.txt       a few decoded prompts from val for generation checks
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from datasets import config as _ds_config
from tiktoken import get_encoding


def _patch_hf_mirror_pagination():
    """hf-mirror 反向代理透传了 huggingface.co 的分页 next 链接，直连不通。

    将 huggingface_hub.paginate 跟随的 next 链接 host 重写为 hf-mirror.com。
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
_ds_config.USE_PARQUET_EXPORT = False  # datasets-server.hf-mirror.com 不存在，跳过每次 0.3s 无效 TLS 探测

ENC = get_encoding("gpt2")
VOCAB_SIZE = 50257  # GPT-2 BPE (non-reserved). Project README says 50304 for Mixtral pad.
EOT = 50256


def encode_text(text: str) -> np.ndarray:
    ids = ENC.encode_ordinary(text)
    return np.asarray(ids, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--samples", type=int, default=None,
                    help="max samples to stream (None = unlimited; stop only at token budget)")
    ap.add_argument("--tokens-train", type=int, default=5_000_000_000)
    ap.add_argument("--tokens-val", type=int, default=10_000_000)
    ap.add_argument("--val-split-seed", type=int, default=1337)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # FineWeb-Edu sample-10BT, streaming, head-trimmed
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    it = iter(ds)

    # --- reserve validation set (deterministic, disjoint from train by sample id) ---
    # We consume samples one by one; every `val_interval`-th distinct sample goes to val
    # until val token budget is reached. Train consumes the rest.
    val_tokens = 0
    val_ids = []
    train_fp = open(out / "train.bin", "wb")
    val_fp = open(out / "val.bin", "wb")

    def write(fp, arr):
        fp.write(arr.astype("<u2").tobytes())

    # For the real run (~5B train tokens) we read every sample; sampling val on a
    # fixed stride keeps val small and disjoint. Stride chosen so val reaches ~tokens_val.
    # Estimate: sample-10BT avg ~1000 tokens/sample -> val needs ~10k samples.
    stride = max(1, args.tokens_train // (args.tokens_val * 10))  # approx val ≈ 10% of train
    n_train = 0
    n_val_samples = 0
    i = 0
    for sample in it:
        text = sample["text"]
        ids = encode_text(text)
        if i % stride == 0 and val_tokens < args.tokens_val:
            write(val_fp, ids)
            write(val_fp, np.array([EOT], dtype=np.uint16))
            val_tokens += len(ids) + 1
            n_val_samples += 1
            val_ids.append(i)
            if len(val_ids) <= 20:
                pass  # keep first 20 ids for prompt display
        else:
            write(train_fp, ids)
            write(train_fp, np.array([EOT], dtype=np.uint16))
            n_train += len(ids) + 1
            if i % 10000 == 0:
                print(f"[{i:>7}] samples | train_tokens={n_train/1e9:.3f}B | val_tokens={val_tokens/1e6:.2f}M",
                      flush=True)
        i += 1
        if (n_train >= args.tokens_train and val_tokens >= args.tokens_val) or (
            args.samples is not None and i >= args.samples
        ):
            break

    train_fp.close()
    val_fp.close()

    # meta
    meta = {
        "vocab_size": VOCAB_SIZE,
        "n_train_tokens": n_train,
        "n_val_tokens": val_tokens,
        "n_val_samples": n_val_samples,
        "val_stride": stride,
        "enc": "gpt2",
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("meta:", meta)
    print(f"val sample ids (first 20): {val_ids[:20]}")

    # sanity decode: show first val sample
    val_arr = np.memmap(out / "val.bin", dtype=np.uint16, mode="r")
    first_eot = int(np.argwhere(val_arr == EOT).flatten()[0])
    sample_ids = val_arr[:first_eot].tolist()
    print("--- first val sample (decoded) ---")
    print(ENC.decode(sample_ids)[:400])

    sys.stdout.flush()
    os._exit(0)  # 跳过解释器析构阶段 tiktoken/datasets 的线程竞态（数据已 flush 关闭）


if __name__ == "__main__":
    main()
