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

## 与 GPT-2 Large 实测对比（同一 lm_eval 环境）

下载官方 gpt2-large 权重（`openai-community/gpt2-large`），在同版本 lm_eval 下两模型各跑 4 任务：

| 任务 | GPT-2 Large (774M dense) | 本 MoE (265M active) | 差距 | 达成度 |
|---|---|---|---|---|
| HellaSwag (acc_norm) | 45.35% | 37.00% | -8.4pp | 82% |
| LAMBADA | 47.66% | 30.62% | -17.0pp | 64% |
| Winogrande | 55.33% | 51.85% | -3.5pp | 94% |
| PIQA (acc_norm) | 69.21% | 66.21% | -3.0pp | 96% |

诚实结论：本模型全面落后 GPT-2 Large（3-17pp），差距合理——active 计算量仅 1/3，训练数据 5B vs ~40B。Winogrande/PIQA 达 dense 的 94%/96%，体现 MoE 稀疏化效率；LAMBADA 是明显短板（长程依赖，30.6% vs 47.7%），后续可加大训练量或增大 active 比例改进。

> 注：此前引用的 GPT-2 Large HellaSwag ≈39-40% 为旧版公开值，实测同环境下为 45.35%（评测版本差异）。

### 扩展基准（9 任务总览）

| 任务 | GPT-2 Large (774M dense) | 本 MoE (265M active) | Δ |
|---|---|---|---|
| HellaSwag | 45.35 | 37.00 | -8.4pp |
| LAMBADA | 47.66 | 30.62 | -17.0pp |
| Winogrande | 55.33 | 51.85 | -3.5pp |
| PIQA | 69.21 | 66.21 | -3.0pp |
| ARC-easy | 46.63 | 51.09 | **+4.5pp** |
| ARC-challenge | 25.09 | 26.96 | **+1.9pp** |
| BoolQ | 60.49 | 60.03 | -0.5pp |
| SciQ | 69.30 | 69.70 | **+0.4pp** |
| OpenBookQA | 31.20 | 31.80 | **+0.6pp** |

**能力画像分化**：知识/事实问答类（ARC×2、SciQ、OpenBookQA）MoE 反超 dense 774M；语言建模/长程依赖类（LAMBADA 最明显）落后。可能因 FineWeb-Edu 教育数据对科学知识覆盖好、MoE 专家在知识检索上分化有效；LAMBADA 受 active 参数与数据量限制。

## 专家利用率分析（事后诊断）

对 checkpoint-38146 在 val.bin 上分析 top-2 路由分布（100 block / 205k tokens）：

**8 个专家全部活跃，但路由高度不均衡**：每层所有专家都有非零使用率，但少数专家过热（如 layer 35 的 expert 2/7 各占 ~47%，其余 6 个各 ~1%），max/min fraction 可达 ~90x。

- **无完全坍缩**：早期"2-3 专家坍缩"结论源于 analyze_experts.py 的 `rl[0]` bug（只统计首 token 路由），已修正（改用全量 token top-2）
- 不均衡使有效容量集中在少数专家，LAMBADA 短板或与此相关
- **均衡实验（2026-08-22）**：续训 checkpoint-38146 + aux 0.1 + z-loss 0.001（500 步），probe 显示 max_fraction 稳定在 0.42-0.43（无改善），live 7.5-7.6/8。**续训+高 aux 短期无法改善已稳定的路由**；真正改善需从零重训（aux 全程强），属高成本可选优化

## 训练后期生成质量演进（checkpoint 对比）

固定 prompt "The history of the Roman Empire"，中途 vs 最终 checkpoint：

| checkpoint | 训练进度 | 生成质量 |
|---|---|---|
| checkpoint-30516 | 4B tokens (80%) | 结构清晰但用词重复（"Roman Empire" 多次复述） |
| checkpoint-38146 | 5B tokens (100%) | 更流畅、信息更丰富（含 Palatium 词源解释）、叙述自然 |

结论：4B→5B 最后一阶段训练仍显著提升生成流畅度与细节，验证训练后期价值。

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
