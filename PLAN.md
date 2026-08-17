# 项目计划

> 本计划按**里程碑**组织，各里程碑内部任务是并行推进而非严格串行。核心铁律：**尽早让训练跑起来，第一个 checkpoint 优先于一切打磨。**

## 项目概述

搭建一个以 GPT-2 tokenizer 为起点、现代 LLaMA 式架构的 8-Expert / top-2 MoE（total ~774M / active ~265M），在单张 RTX 5090 上从零预训练约 5B tokens，跑通"数据 → 预训练 → 验证 loss 收敛 → 生成"的完整闭环。

---

## 里程碑 1：环境与数据管线

**目标**：跑通"原始语料 → GPT-2 token 流 → train/val 划分"的全链路。

- [ ] 配置训练环境（CUDA + PyTorch + transformers + tiktoken + datasets + lm-eval-harness）
- [ ] 下载 FineWeb-Edu `sample-10BT`（streaming，取前 N 条凑够 5B+ tokens）
- [ ] 编写数据预处理脚本：GPT-2 BPE 编码 → uint16 token 流（`train.bin` / `val.bin`）
- [ ] 划分固定验证集（约 10M tokens，与训练集严格不重叠）
- [ ] 冒烟验证：跑通一个小数据子集，确认 token 流产出正确

**验收**：`prepare.py` 可一键产出 train/val token 流，尺寸符合预期。

---

## 里程碑 2：架构搭建与冒烟测试

**目标**：模型能前向/反向、loss 单调下降，全链路（数据→模型→loss→生成）贯通。

- [ ] 用 `MixtralConfig` 搭建模型（超参见 README「技术要点-架构」）
- [ ] 配置 `Trainer`：bf16、gradient checkpointing、warmup + cosine、断点续训
- [ ] 用 TinyStories 小语料跑 ~1000 步冒烟测试（几十分钟级），确认：
  - [ ] loss 从初始 ~10.8 明显下降
  - [ ] MoE aux loss / router logits 正常（无 NaN、无专家坍缩）
  - [ ] 生成脚本能出合理文本
- [ ] 实测吞吐（tokens/s）与显存占用，用于校准里程碑 3 的规模

**验收**：冒烟训练 loss 单调下降，生成可用，吞吐/显存实测数据记录在案。

---

## 里程碑 3：正式预训练

**目标**：在 FineWeb-Edu 上完成约 5B tokens 的主训练。

- [ ] 启动主训练（5B tokens，预计数天级）
- [ ] 每 ~1B tokens 保存 checkpoint
- [ ] 持续监控：
  - [ ] val loss 曲线（随 cosine 调度平滑下降）
  - [ ] 专家负载均衡（max/min expert fraction，防坍缩）
  - [ ] 生成样例随训练步数的质量演进
- [ ] 训练结束前确认最终 val loss 与专家利用率

**验收**：val loss 从 ~10.8 收敛至 ~4.x 量级；生成文本语法正确、语义连贯；专家利用率无明显坍缩。

---

## 里程碑 4：验证与评测

**目标**：产出"训成了"的可信证据。

- [ ] 用固定 prompt 集对比多个 checkpoint 的生成质量（500 步 / 中途 / 最终）
- [ ] 用 lm-eval-harness 跑 HellaSwag（4-choice 常识推理）
- [ ] 汇总 val loss 曲线图、生成样例、评测分数

**验收**：生成连贯 + HellaSwag 显著高于随机（25%）；有可视化材料可展示。

---

## 里程碑 5：文档与收尾

**目标**：项目可复现、可展示。

- [ ] 整理 `README.md`：架构、数据、训练、验证、结果
- [ ] 保存 checkpoint、训练日志、评测脚本
- [ ] 沉淀复盘：哪些配置有效、哪些坑踩过、为什么
- [ ] 将项目成果整理成简历条目

**验收**：他人按文档可从零复现；简历条目含具体数字与结果。

---

## 关键决策记录

| 决策点 | 结论 | 依据 |
|---|---|---|
| 目标是什么 | 跑通完整预训练闭环，不做 dense 对比、不发论文 | 个人项目定位 |
| 架构 | LLaMA 式（RMSNorm/RoPE/SwiGLU/GQA）+ 8-Expert top-2 | 现代主流范式 + MoE 稀疏化 |
| 规模 | total ~774M / active ~265M | 对齐 GPT-2 large；单卡 32GB 安全档 |
| 数据 | FineWeb-Edu sample-10BT | 内置质量过滤+去重，小规模首选 |
| tokenizer | GPT-2 byte-level BPE（50304） | GPT-2 继承点，免训练 |
| 训练量 | ~5B tokens | 单卡 2–3 天量级，收敛与时间平衡 |
| 对比范式 | 不设 dense baseline | 项目定位为"跑通"而非"证明改进" |
