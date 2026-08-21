#!/usr/bin/env python3
"""
验证 MoE 专家利用率：事后分析已训练模型的路由分布，确认无专家坍缩。

在 val.bin 上跑若干 block，统计每层 top-2 专家的 token 分配，
输出 max/min fraction 与 max/min ratio（>1 越大越不均，接近 1 越均衡）。
坍缩判据：某专家 fraction 接近 0 或 max/min ratio 极大。
"""
import argparse
import numpy as np
import torch
from transformers import MixtralConfig, MixtralForCausalLM

N_EXPERTS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="out/val.bin")
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--seq", type=int, default=2048)
    args = ap.parse_args()

    cfg = MixtralConfig.from_pretrained(args.ckpt)
    model = MixtralForCausalLM.from_pretrained(args.ckpt, config=cfg)
    model.eval().cuda()

    arr = np.memmap(args.data, dtype=np.uint16, mode="r")
    counts = {}  # layer -> expert token count
    total = 0
    with torch.no_grad():
        for b in range(args.blocks):
            i = (b * args.seq) % (len(arr) - args.seq)
            ids = torch.from_numpy(arr[i:i + args.seq].astype(np.int64)).unsqueeze(0).cuda()
            out = model(ids, output_router_logits=True)
            for li, rl in enumerate(out.router_logits):
                # rl: [num_tokens, num_experts]; 对全部 token 取 top-2（原 rl[0] 只取首 token 是 bug）
                top2 = torch.topk(rl, 2, dim=-1).indices  # [num_tokens, 2]
                cnt = torch.bincount(top2.flatten(), minlength=N_EXPERTS).float()
                counts[li] = counts.get(li, torch.zeros(N_EXPERTS)) + cnt.cpu()
            total += args.seq

    print(f"total tokens analyzed: {total}  layers: {len(counts)}")
    ratios = []
    for li in sorted(counts):
        frac = counts[li] / counts[li].sum()
        r = float(frac.max() / frac.min())
        ratios.append(r)
        print(f"layer {li:>2}: min={frac.min():.3f} max={frac.max():.3f} "
              f"max/min={r:.2f}  per_expert={['%.2f' % v for v in frac.tolist()]}")
    print(f"\nmax/min ratio across layers: mean={np.mean(ratios):.2f} max={np.max(ratios):.2f}")
    print("判断: max/min < 3 视为均衡（无坍缩）；某专家 fraction≈0 或 ratio 极大则坍缩")


if __name__ == "__main__":
    main()
