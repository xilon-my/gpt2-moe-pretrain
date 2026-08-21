# 最终结果（2026-08-21 完成）

GPT-2 → 现代 LLaMA 式 8-Expert/top-2 MoE 预训练完整闭环，全部里程碑验收通过。

## 模型

- 架构：Mixtral 8-Expert/top-2 MoE，LLaMA 范式（RMSNorm/RoPE/SwiGLU/GQA）
- 规模：**total 775.0M / active 265.4M**
- 配置：36 层 / hidden 768 / 12 头(head_dim 64) / 4 KV 头 / expert intermediate 1024 / seq 2048 / vocab 50304 / weight tying

## 训练

- 数据：FineWeb-Edu sample-10BT → GPT-2 BPE，train 5B tokens + val 10M tokens（uint16）
- 训练：bf16 混合精度，fp32 AdamW，warmup 500 + cosine（退火至 ~10%），batch 64，38146 步（91.9 小时）
- **最终 val loss：2.834**（验收标准 ~4.x，大幅超越）
- 最终 train loss：3.248

## 验证

| 验收项 | 标准 | 结果 | 状态 |
|---|---|---|---|
| val loss 收敛 | ~4.x | **2.834** | ✅ |
| 生成连贯文本 | 连贯 | 罗马帝国 prompt 生成连贯历史叙述 | ✅ |
| HellaSwag | >25% 随机 | **acc_norm 37.0%** | ✅ |

HellaSwag 对比参考：GPT-2 Large (774M dense) ≈ 39% acc_norm。本模型 265M active 达到 37%，表现优秀。

## 产物

- checkpoint：`/root/shared-nvme/gpt2-moe/runs/main/checkpoint-38146`（服务器）
- 数据：`/root/shared-nvme/gpt2-moe/out/{train,val}.bin`（服务器）
- 评测：`/root/shared-nvme/gpt2-moe/results/hellaswag/`（服务器）
- 代码：`prepare.py` / `train.py` / `generate.py` / `moe_setup.sh`（本仓库）

## 踩坑记录

1. hf-mirror 反向代理透传 `huggingface.co` 分页 next 链接 → monkeypatch `_get_next_page` 重写 host
2. `--samples` 终止条件 bug 导致 smoke 变全量 → 修复为 `samples=None` 只靠 token 预算终止
3. transformers 5.x：`overwrite_output_dir` 已移除；GPT-2 需设 `pad_token`
4. 生成时 `load_balancing_loss` 尺寸 bug（自回归长度变化）→ 推理时关 `output_router_logits`
5. stdout 重定向 loss 缓冲不落盘 → `python -u`
6. lm-eval-harness PyPI 已下架 → GitHub 浅克隆 + `git restore` 修复不完整 checkout + 升级 typing_extensions
7. prepare 退出 `PyGILState_Release` 竞态（不影响数据）→ `os._exit(0)`
