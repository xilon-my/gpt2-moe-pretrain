# GPT-2 → Modern MoE：语言模型预训练

以 GPT-2 的 tokenizer 与数据管线为起点，搭建现代 LLaMA 式 MoE 架构，从零完成一个小规模语言模型的**预训练完整闭环**（数据处理 → 预训练 → 验证 loss 收敛 → 生成）。

## 项目目标

- 完整跑通一个 MoE 语言模型的预训练全流程（不做 dense baseline 对比、不发表论文，以"跑通闭环"为唯一目标）
- 架构：现代 LLaMA 范式（RMSNorm / RoPE / SwiGLU / GQA）+ **8-Expert / top-2 稀疏 MoE**
- 规模：**total ~774M / active ~265M**，对齐 GPT-2 large 的层数与规模
- 预算：单张 RTX 5090（32GB）可训，约 **5B tokens**
- 验收标准：验证 loss 明显收敛 + 生成连贯文本 + HellaSwag 显著高于随机（25%）

## 技术要点

### 架构
- **MoE 配置**：`MixtralConfig`，`num_local_experts=8`，`num_experts_per_tok=2`，`router_aux_loss_coef=0.01`，`output_router_logits=True`
- **现代技巧**：PreNorm + RMSNorm、RoPE、SwiGLU、GQA（4 组 KV）
- **GPT-2 继承点**：Byte-Level BPE tokenizer（vocab 50304）；规模叙事对标 gpt2-large
- **模型超参**：36 层 / hidden 768 / 12 头（head_dim 64）/ kv 头 4 / expert intermediate 1024 / seq 2048 / weight tying

### 数据
- 语料：**FineWeb-Edu**（`sample-10BT` 流式取前 N 条，够 5B+ tokens 即可）
- 预处理：GPT-2 BPE 编码为 token 流（uint16），划分 train / val（val 约 10M tokens，固定用于对比）
- 无需自行清洗去重：FineWeb-Edu 已内置质量过滤（教育过滤）与 MinHash 近重复去重

### 训练
- 精度：**bf16 混合精度**（先 bf16 求稳，后续可探索 FP8）
- 优化器：fp32 AdamW（bf16 权重）+ warmup + cosine 调度（退火到 10%）
- 内存：~12B/param × 774M total ≈ 9.3GB，32GB 单卡余量充足
- 吞吐：active 265M × 25–30k tokens/s，5B tokens 约 2–3 天训完
- 断点：每 ~1B tokens 保存 checkpoint

### 验证
- **val loss 曲线**：从初始 ~10.8（ln 50304）单调下降至 ~4.x
- **生成演示**：固定 5–10 个 prompt，对比不同 checkpoint 的生成质量演进
- **HellaSwag**：lm-eval-harness 跑 4-choice 常识推理，明显高于随机 25% 即算管线成功

## MoE 专项风险与对策

| 风险 | 对策 |
|---|---|
| 专家坍缩（routing collapse） | aux loss 系数 0.01 起步，监控 max/min expert 负载；必要时上调或开 noisy router |
| 冷启动慢 | 训练早期 MoE 专家分化慢属正常；先以 1000 步冒烟验证 loss 趋势 |
| 显存超限 | 774M total 在 32GB 内无压力；如加长 seq 需配合 gradient checkpointing |
| FP8 不稳定 | 先 bf16 跑通，FP8 仅作可选提速 |

## 目录结构

```
.
├── README.md    # 项目概述（本文档）
├── PLAN.md      # 项目计划（里程碑与任务清单）
└── .gitignore
```

## 技术栈

PyTorch · transformers（`MixtralForCausalLM` / `Trainer`）· tiktoken · datasets · lm-eval-harness

## 结果（2026-08-21 完成）

- **最终 val loss 2.834**（验收 ~4.x）、train loss 3.248，5B tokens 训练（91.9h，单卡 RTX 5090）
- **HellaSwag acc_norm 37.0%**（随机 25%）
- **与 GPT-2 Large 实测对比**（同一 lm_eval 环境）：HellaSwag 45.35% vs 37.0%、LAMBADA 47.66% vs 30.62%、Winogrande 55.33% vs 51.85%、PIQA 69.21% vs 66.21%——MoE（265M active）以 1/3 计算量达到 dense 774M 的 64-96% 效果
- 详细数据与踩坑记录见 `RESULTS.md`

## 参考

- [Mixtral of Experts (arXiv:2401.04088)](https://arxiv.org/abs/2401.04088)
- [DeepSeek-MoE (arXiv:2401.06066)](https://arxiv.org/abs/2401.06066)
- [ST-MoE (arXiv:2202.08906)](https://arxiv.org/abs/2202.08906)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [swag2198/build-gpt2-moe](https://github.com/swag2198/build-gpt2-moe)（GPT-2 small + 8/top-2 MoE 从零预训练先例）
