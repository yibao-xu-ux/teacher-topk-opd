# Teacher-TopK On-Policy Distillation

本项目基于论文 **Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes** 及其开源代码进行复现与实验扩展。

本项目主要对比：

- Original OPD：基于 sampled token 的原始 On-Policy Distillation
- Teacher-TopK OPD：基于 Teacher Top-K 分布的截断 reverse KL 蒸馏

同时加入一组用于分析 Student / Teacher 分布差异的诊断指标，以研究不同 OPD 目标在训练动态和最终数学推理能力上的差异。

## 项目来源

本项目基于以下开源项目修改：

- 上游仓库：hhh675597/revisiting_opd
- 训练框架：verl

上游项目采用 Apache License 2.0，本仓库保留原始 LICENSE 和 Notice.txt 文件。

本仓库中的修改和实验主要用于论文复现、方法对比和个人学习研究。

## 主要实验

本项目主要进行了两组对照实验。

### 1. Original OPD

使用原始 sampled-token OPD 训练方式。

对应脚本：

examples/opd/opd_original_1.5b_mathtemplate_boxed_2gpu.sh

### 2. Teacher-TopK OPD

在每个 Student rollout token 位置，使用 Teacher 的 Top-K token 分布作为蒸馏目标，并使用截断 reverse KL 进行优化。

对应脚本：

examples/opd/opd_topk_1.5b_mathtemplate_boxed_2gpu.sh

## 实验模型

Student：

Qwen2.5-1.5B-Instruct

Teacher：

Qwen2.5-Math-1.5B-Instruct

## 诊断指标

为了分析 Student 和 Teacher 在 rollout 状态下的分布差异，本项目加入了以下指标：

- distillation/overlap_ratio  
  Teacher Top-K token 与 Student Top-K token 的重合比例。

- distillation/overlap_token_advantage  
  在 Teacher / Student Top-K 重合 token 上计算的相对概率优势。

- distillation/student_entropy  
  Student 在当前 rollout state 下的分布熵。

- distillation/teacher_entropy  
  Teacher 在相同 rollout state 下的分布熵。

- distillation/entropy_gap  
  Teacher 与 Student 熵差的平均绝对值。

这些指标仅用于训练过程分析，不参与反向传播。

## 主要修改文件

核心代码修改集中在：

verl/workers/actor/dp_actor.py

verl/workers/fsdp_workers.py

verl/trainer/ppo/ray_trainer_multitask.py

verl/utils/reward_score/math_dapo.py

主要修改包括：

- Teacher Top-K logits / indices 的获取
- Student 在 Teacher Top-K token 上的 logits 计算
- Teacher-TopK reverse KL loss
- Original OPD 和 Teacher-TopK OPD 的统一诊断指标
- 数学答案 boxed 格式提取与评测兼容

## 当前实验观察

在当前实验配置下，Teacher 在 held-out 数学数据上的单次 pass@1 明显高于 Student。

但 Original OPD 和 Teacher-TopK OPD 的最终效果较为接近，Teacher-TopK OPD 暂未表现出稳定且显著的性能优势。

同时，两种方法在以下诊断指标上的训练动态也较为接近：

- overlap_ratio
- overlap_token_advantage
- student_entropy
- teacher_entropy
- entropy_gap

当前实验结果表明：

> 单纯增加 Teacher Top-K token-level supervision，并不一定能够直接转化为更强的 sequence-level 数学推理能力。

后续还可以进一步研究：

- 多次随机种子实验
- 更稳定的多次采样评测
- 不同 Top-K 大小
- trajectory-level / sequence-level distillation
- Student 错误 rollout 状态对 Teacher supervision 有效性的影响

## 仓库说明

本仓库只保留与本次复现和改进实验直接相关的代码与脚本，不包含：

- 模型权重
- checkpoint
- W&B 本地文件
- Ray 日志
- 大规模训练数据
