# Teacher-TopK On-Policy Distillation

本项目基于论文 **Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes** 及其开源代码进行复现与实验扩展。

项目核心目标是比较两种 On-Policy Distillation（OPD）方法：

- **Original OPD**：基于 sampled token 的原始 OPD
- **Teacher-TopK OPD**：在 Student rollout state 上，引入 Teacher Top-K token 分布，并使用截断 reverse KL 作为蒸馏目标

同时，本项目加入了一组 Student / Teacher 分布诊断指标，用于分析两种 OPD 方法在训练动态上的差异。

---

## 1. 项目背景

On-Policy Distillation（OPD）的基本流程是：

1. Student 根据当前策略生成 rollout；
2. Teacher 在 Student 生成的轨迹上提供监督；
3. Student 根据 Teacher 提供的分布信息进行更新。

Original OPD 的训练信号主要集中在 Student 实际采样出的 token 上。

本项目进一步尝试：

> 不只利用 sampled token，而是显式利用 Teacher 在当前位置概率最高的 Top-K token 分布。

希望通过更丰富的 token-level supervision，使 Student 更充分地吸收 Teacher 的知识。

---

## 2. 方法对比

### 2.1 Original OPD

Original OPD 使用 sampled-token 形式的训练目标。

本实验主要配置：

    algorithm.adv_estimator=opd
    algorithm.opd.topk=False
    actor_rollout_ref.actor.kl_loss_type=k1
    actor_rollout_ref.actor.use_kl_loss=False
    algorithm.use_kl_in_reward=True

训练脚本：

    examples/opd/opd_original_1.5b_mathtemplate_boxed_2gpu.sh

---

### 2.2 Teacher-TopK OPD

Teacher-TopK OPD 在每个 Student rollout token 位置执行以下步骤：

1. 获取 Teacher Top-K token；
2. 获取 Student 在相同 Top-K token 上的 logits；
3. 对 Teacher Top-K 分布和 Student 对应分布进行归一化；
4. 使用截断 reverse KL 进行优化。

本实验使用：

    Top-K = 32
    KL type = full_reverse
    Top-K source = Teacher

主要配置：

    algorithm.adv_estimator=placeholder
    actor_rollout_ref.actor.kl_loss_type=full_reverse
    actor_rollout_ref.actor.kl_topk_tokens=32
    actor_rollout_ref.actor.kl_topk_source=ref
    actor_rollout_ref.actor.use_kl_loss=True
    algorithm.use_kl_in_reward=False

训练脚本：

    examples/opd/opd_topk_1.5b_mathtemplate_boxed_2gpu.sh

---

## 3. 实验设置

### 3.1 模型

Student：

    Qwen2.5-1.5B-Instruct

Teacher：

    Qwen2.5-Math-1.5B-Instruct

---

### 3.2 硬件

正式对照实验使用：

    2 × NVIDIA A100-SXM4-40GB

---

### 3.3 训练数据

训练集包含：

    1600 math prompts

两组实验使用相同训练数据。

---

### 3.4 验证数据

主要使用两组验证数据：

| 数据集 | 数量 | 用途 |
|---|---:|---|
| AIME24 | 30 | 辅助评估 |
| Held-out Math | 200 | 主要评估 |

其中 held-out 200 题作为两种 OPD 方法的主要比较指标。

---

### 3.5 主要训练配置

    train_batch_size = 8 prompts
    group_size = 8
    rollouts per training step = 64

    ppo_mini_batch_size = 32
    ppo_micro_batch_size_per_gpu = 1

    max_prompt_length = 2048
    max_response_length = 4096

    learning_rate = 2e-6

    rollout_top_p = 0.9

    validation_temperature = 1.0
    validation_top_p = 0.9
    validation_do_sample = True

    test_freq = 25
    save_freq = 50

除 OPD objective 本身外，两组实验尽量保持相同的：

- Student
- Teacher
- 训练数据
- 验证数据
- rollout sampling
- batch size
- learning rate
- 最大上下文长度
- 验证频率

从而尽可能进行公平对照。

---

## 4. 数学答案评测兼容

为了兼容本实验模型的答案格式，本项目修改了：

    verl/utils/reward_score/math_dapo.py

使 scorer 可以识别包括以下形式在内的答案：

    Answer: 42

    Answer: \boxed{42}

    \boxed{42}

最终 evaluation correctness 定义为：

    正确：1
    错误：0

因此：

    val/math_dapo/test_score = 0.155

表示 held-out 数据集上的正确率为：

    15.5%

对于 200 道 held-out 题，相当于：

    31 / 200 correct

---

## 5. Student / Teacher 动态诊断指标

为了分析不同 OPD objective 是否真正改变了 Student 与 Teacher 的分布关系，本项目额外实现了 5 个诊断指标。

这些指标：

> 仅用于 logging，不参与 loss，也不参与 backward。

---

### 5.1 overlap_ratio

指标名称：

    distillation/overlap_ratio

含义：

> Teacher Top-K token 中，有多少同时出现在 Student 自己的 Top-K token 中。

该指标用于衡量 Student 和 Teacher 在高概率候选 token 上的一致程度。

例如：

    overlap_ratio = 0.55

表示 Teacher Top-K 中大约 55% 的 token 同时存在于 Student Top-K 中。

---

### 5.2 overlap_token_advantage

指标名称：

    distillation/overlap_token_advantage

计算时首先找到 Teacher Top-K 和 Student Top-K 的交集 token，然后分别在交集上重新归一化 Student / Teacher 概率。

该指标用于观察：

> 在 Teacher 和 Student 都认为重要的 token 上，两者的概率分配是否仍然存在明显差异。

实验过程中该指标通常接近 0，并略为负值。

---

### 5.3 student_entropy

指标名称：

    distillation/student_entropy

表示 Student 在当前 rollout state 上完整词表概率分布的熵。

---

### 5.4 teacher_entropy

指标名称：

    distillation/teacher_entropy

表示 Teacher 在相同 rollout state 上完整词表概率分布的熵。

---

### 5.5 entropy_gap

指标名称：

    distillation/entropy_gap

计算 Teacher 与 Student 熵差的绝对值：

    |H_teacher - H_student|

然后在有效 rollout token 上取平均。

该指标用于衡量 Teacher 与 Student 的整体分布不确定性差异。

---

## 6. Teacher 基础能力评估

为了判断 OPD 性能较低是否是因为 Teacher 本身能力不足，本项目首先单独评测 Teacher：

    Qwen2.5-Math-1.5B-Instruct

在 held-out 200 数学题上，Teacher 的单次 Pass@1 为：

| Model | Correct | Held-out Pass@1 |
|---|---:|---:|
| Qwen2.5-Math-1.5B-Instruct | 81 / 200 | **40.5%** |

这说明 Teacher 本身明显强于经过 OPD 训练后的 Student。

因此：

> OPD 最终性能较低不能简单归因于 Teacher 能力不足，Teacher 与 Student 之间仍然存在较大的可蒸馏能力空间。

---

## 7. Original OPD vs Teacher-TopK OPD

held-out 200 验证结果如下：

| Step | Original OPD | Teacher-TopK OPD |
|---:|---:|---:|
| 0 | 9.0% | 9.0% |
| 25 | 14.5% | 14.0% |
| 50 | 14.5% | 13.5% |
| 75 | 12.5% | 15.5% |
| 100 | 9.5% | 12.0% |
| 125 | 14.0% | 13.5% |
| 150 | 15.5% | 12.5% |

两种方法的最佳 held-out 结果为：

| Method | Best Held-out Pass@1 |
|---|---:|
| Original OPD | **15.5%** |
| Teacher-TopK OPD | **15.5%** |
| Teacher | **40.5%** |

在本次实验中：

> Teacher-TopK OPD 没有表现出相对于 Original OPD 稳定且显著的最终性能优势。

需要注意的是，本实验 validation 使用：

    temperature = 1.0
    top_p = 0.9
    do_sample = True

并且每道题仅生成一个 response。

因此不同 checkpoint 之间会存在一定随机采样波动。

---

## 8. AIME24 结果

AIME24 只有 30 道题。

因此单题就对应：

    1 / 30 ≈ 3.33%

两种方法实验过程中都曾达到：

    2 / 30 ≈ 6.67%

但由于样本数量较小，AIME24 曲线的随机波动明显高于 held-out 200。

因此本项目：

> 主要使用 held-out 200 作为方法比较指标，将 AIME24 作为辅助参考。

---

## 9. 训练动态观察

虽然 Original OPD 和 Teacher-TopK OPD 使用了不同的优化目标，但五个 Student / Teacher diagnostics 的训练曲线整体非常接近。

实验过程中通常观察到：

    overlap_ratio ≈ 0.45 ~ 0.58

即 Student 和 Teacher 的 Top-K token 通常只有约一半重合。

同时：

    overlap_token_advantage

长期接近 0，并略为负值。

另外：

    student_entropy
    teacher_entropy
    entropy_gap

在两种 OPD 方法下也没有出现明显不同的长期趋势。

这说明：

> Teacher-TopK objective 虽然显式增加了 Teacher token distribution supervision，但并没有明显改变 Student 与 Teacher 的局部分布关系。

这与最终任务准确率没有明显提升的结果是相互一致的。

---

## 10. 一个可能的瓶颈：错误 rollout state

Teacher 独立进行数学推理时，在 held-out 数据上的 Pass@1 为：

    40.5%

而两种 OPD 方法训练后的 Student 最好只有：

    约 15.5%

说明 Teacher 的能力并没有被充分迁移。

一个可能的原因是：

> OPD 中 Teacher 的 supervision 是建立在 Student 自己生成的 rollout prefix 上的。

如果 Student 当前 reasoning prefix 是合理的：

    Student correct prefix
            ↓
    Teacher conditioned on correct state
            ↓
    Teacher supervision 较有价值

但如果 Student 在早期 reasoning 中已经进入错误轨迹：

    Student wrong reasoning prefix
            ↓
    Teacher conditioned on wrong state
            ↓
    Teacher 只能基于错误上下文继续预测
            ↓
    token-level supervision 很难恢复整条 reasoning trajectory

因此：

> Teacher 在独立推理时能力很强，并不意味着这些能力可以通过 Student-generated states 上的 token-level supervision 完整迁移。

这可能解释 Teacher 40.5% 与 OPD Student 约 15.5% 之间仍然存在较大差距。

---

## 11. 当前实验结论

### 结论 1：Teacher 明显强于 Student

    Teacher held-out Pass@1 = 40.5%

而 OPD Student 最好约为：

    15.5%

因此仍然存在较大的 Teacher-Student capability gap。

---

### 结论 2：Teacher-TopK OPD 暂未明显优于 Original OPD

本次实验中：

    Original OPD best ≈ 15.5%
    Teacher-TopK OPD best ≈ 15.5%

因此当前实验不能支持：

> 增加 Teacher Top-K supervision 必然能够显著提高 OPD 的数学推理性能。

---

### 结论 3：两种方法的分布动态高度接近

两种方法在以下指标上的整体趋势较为接近：

    overlap_ratio
    overlap_token_advantage
    student_entropy
    teacher_entropy
    entropy_gap

说明更加丰富的 Teacher token-level supervision 并没有明显改变 Student / Teacher 的整体局部分布关系。

---

### 结论 4：OPD 的瓶颈可能不仅在 token supervision

OPD 的关键问题可能不仅是：

    Teacher 在一个 token 位置提供多少概率信息

还可能在于：

    Teacher 是在什么样的 Student-generated state 上提供监督

因此 sequence-level reasoning trajectory 的质量可能比单个 token 位置的监督丰富程度更加关键。

---

## 12. 后续实验方向

后续可以进一步研究：

- 不同 Teacher Top-K 大小，例如 K=8 / 16 / 64
- 多随机种子重复实验
- 固定随机种子的稳定 evaluation
- 多次 sampled Pass@1 后取平均
- trajectory-level distillation
- sequence-level Teacher correction
- 对错误 Student rollout prefix 进行 filtering / rejection
- 根据 Student / Teacher disagreement 动态选择蒸馏 token
- 根据 rollout difficulty 动态选择训练样本

---

## 13. 主要代码修改

核心代码修改集中在：

    verl/workers/actor/dp_actor.py

    verl/workers/fsdp_workers.py

    verl/trainer/ppo/ray_trainer_multitask.py

    verl/utils/reward_score/math_dapo.py

主要实现内容包括：

- Teacher Top-K logits / indices 获取
- Student 在 Teacher Top-K token 上的 logits 获取
- Teacher-TopK truncated reverse KL
- Student own Top-K diagnostics
- Original OPD / Teacher-TopK OPD 统一诊断指标
- Teacher / Student entropy 统计
- Original OPD diagnostics-only forward path
- math boxed-answer scorer 兼容

---

## 14. 运行方法

### Original OPD

    bash examples/opd/opd_original_1.5b_mathtemplate_boxed_2gpu.sh

### Teacher-TopK OPD

    bash examples/opd/opd_topk_1.5b_mathtemplate_boxed_2gpu.sh

模型和数据路径支持通过环境变量覆盖。

例如：

    STUDENT_MODEL=/path/to/student \
    MATH_TEACHER=/path/to/teacher \
    TRAIN_DATA=/path/to/train.parquet \
    VAL_DATA=/path/to/val.parquet \
    HELDOUT_DATA=/path/to/heldout.parquet \
    bash examples/opd/opd_topk_1.5b_mathtemplate_boxed_2gpu.sh

---

## 15. 项目来源

本项目基于开源项目：

**Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes**

上游仓库：

    hhh675597/revisiting_opd

训练框架基于：

    verl

本仓库是在上游代码基础上进行的论文复现、实验修改和进一步分析。

---

## 16. License

上游项目采用 **Apache License 2.0**。

本仓库保留原项目的：

    LICENSE
    Notice.txt

文件，以保留原项目的许可证和相关版权声明。

---

## 17. 仓库说明

本仓库仅保留与本次复现和改进实验直接相关的代码与脚本，不包含：

- 模型权重
- checkpoint
- 训练数据
- W&B 本地缓存
- Ray 日志
- 其他大型训练产物

---

## 18. 实验环境

本项目正式实验使用的主要软件环境如下：

| Component | Version |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.57.3 |
| vLLM | 0.8.5 |
| Ray | 2.46.0 |
| Hydra Core | 1.3.5 |
| OmegaConf | 2.3.1 |
| pandas | 2.3.3 |
| PyArrow | 25.0.0 |
| W&B | 0.24.0 |
| FlashAttention | 2.7.0.post2 |

正式对照实验硬件：

    2 × NVIDIA A100-SXM4-40GB

本项目所基于的上游 revisiting_opd 代码版本：

    10369595e886ebdd5c703b37801b4f71226b4885

核心 Python 依赖见：

    requirements.txt

需要注意，CUDA、NVIDIA Driver、NCCL 等系统级依赖未写入 requirements.txt。
