# EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models

## 输入覆盖范围

- 来源：`C:\Users\Administrator\Zotero\storage\NFHPC7RZ\Dong 等 - 2026 - EXPO-FT Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models.pdf`
- 覆盖级别：全文，包括主文、实验、附录消融、任务设置、训练细节和 baseline 实现。
- 边界说明：本文笔记基于本地 PDF 阅读与对话中的概念澄清，没有额外核验代码仓库当前状态。

## 一句话总结

EXPO-FT 的核心是：**用预训练 VLA 提供强行为先验，用 edit policy 在 VLA 动作附近做局部修正，用 Q function 选择高价值动作，再通过真实机器人在线 RL 把 VLA 从“会做但不够稳”推到“部署级可靠”。**

它不是从零训练机器人策略，也不是只做 supervised fine-tuning，而是把 VLA 放进一个 off-policy RL fine-tuning 系统里，让真实任务成功率直接成为优化目标。

## 论文定位

论文想解决的问题是：

> 预训练 VLA 已经能完成很多任务，但真实部署需要接近稳定成功；如何用很少真实机器人交互，把 VLA 的成功率快速提升到高可靠水平？

它处在三个方向之间：

- 传统 real-world RL：能直接优化 reward，但通常训练小 Gaussian policy，不能充分利用大 VLA 先验。
- VLA supervised fine-tuning / HG-DAgger：能利用 VLA 和人类纠正，但本质还是 imitation learning，不直接优化任务成功率。
- VLA RL / diffusion-flow policy RL：能利用生成式 policy 先验，但一些方法受 latent/noise space 或 frozen prior 限制，最终可靠性不足。

EXPO-FT 的主张是：

```text
pretrained VLA prior
+ off-policy RL
+ chunk-level edit policy
+ Q-based candidate selection
+ human-in-the-loop acceleration
= sample-efficient and reliable VLA finetuning
```

## 研究问题

### 论文试图解决什么？

给定一个预训练 VLA `π_VLA`，它已经从大量机器人 demonstrations 中学到通用操作能力，但在某个真实任务上成功率不够高。EXPO-FT 要用少量真实机器人在线数据，将其微调到高成功率。

### 为什么重要？

真实机器人数据昂贵：

- 每次 trial 都需要真实时间。
- 失败可能导致物体掉落、reset、人类介入或设备损耗。
- 稀疏成功奖励使从零 RL 很难。

所以机器人部署需要的是：

```text
少量真实交互
+ 高最终成功率
+ 稳定可复现的训练流程
```

这就是 sample efficiency 和 reliability 同时重要的原因。

## 背景概念

### Pretrained VLA

`pretrained VLA` 是已经在大量机器人数据上预训练过的 Vision-Language-Action 模型。

输入通常包括：

```text
视觉图像 / 多视角 RGB
+ 语言指令
+ 机器人自身状态 proprioception
```

输出是机器人动作，通常是一段 action chunk。

预训练 VLA 的价值在于它不是白纸，已经学到：

- 物体和场景视觉表示。
- 语言指令和目标的对应关系。
- 常见操作模式，如抓取、放置、插入、工具使用。
- 比随机策略更合理的动作分布。

EXPO-FT 不是从零训练，而是在这个先验附近做 RL 改进。

### Sample Efficiency

`sample efficiency` 是样本效率，指：

> 用尽可能少的真实交互数据，把策略学到足够好。

在机器人里，sample 可以是：

- 一个 control step。
- 一个 action chunk。
- 一个 episode。
- 一次真实 trial。
- 几分钟真实机器人运行数据。

EXPO-FT 的核心 claim 是：平均 **19.1 分钟 online robot data**，在 8 个真实任务上达到 **30/30**。

### Replay Buffer

`replay buffer` 是机器人交互经验仓库。

普通单步 RL 中，一条 transition 是：

```text
(s_t, a_t, r_t, s_{t+1})
```

EXPO-FT 使用 action chunk，更接近：

```text
(s_t, a_{t:t+C}, r_t, s_{t+C})
```

Replay buffer 中会包含：

- 初始 human demonstrations。
- VLA / edit policy 自己执行的数据。
- human intervention 覆盖后的动作数据。
- 成功轨迹。
- 失败轨迹。

Off-policy RL 能反复利用 replay buffer 中的新旧数据，所以真实交互不只用一次。

### Q Function

Q function 写作：

```text
Q(s, a)
```

含义是：

> 在状态 `s` 下执行动作 `a`，未来能获得的累计回报期望。

如果任务只有最终成功奖励：

```text
成功 = 1
失败 = 0
```

那么 Q 值有时近似表示“这个动作会通向成功的长期价值”，但它严格来说不是简单成功概率。

在 EXPO-FT 中，Q function 评价的是 action chunk：

```text
Q(s_t, a_{t:t+C})
```

也就是“从当前状态执行这一段动作，未来成功价值有多高”。

### TD Learning

TD learning 的数学依据是 Bellman equation。

正确的价值函数应满足：

```text
当前价值 = 当前奖励 + 折扣后的未来价值
```

TD target 形式：

```text
y_t = r_t + gamma * Q_target(s_{t+1}, a^*_{t+1})
```

TD loss：

```text
L_Q = (y_t - Q(s_t, a_t))^2
```

EXPO-FT 的 critic 通过 TD learning 学会判断：

- 哪些动作 chunk 会走向成功。
- 哪些动作 chunk 会导致失败。
- 哪些 edit 能把 VLA 原始动作修得更好。

### Target Critic

EXPO-FT 中有：

```text
online critic: Q_phi
target critic: Q_phi'
```

online critic 快速学习，负责当前估计和动作选择。target critic 通过 Polyak averaging 慢慢跟随 online critic，用来构造稳定 TD target。

慢更新公式：

```text
phi' <- tau * phi + (1 - tau) * phi'
```

target critic 慢不是缺点，而是稳定机制：让 TD target 不会随着 online critic 每次梯度更新剧烈跳动。代价是 target 有滞后，所以 `tau` 是稳定性和学习速度的折中。

## 核心方法

### 整体流程

EXPO-FT 一次决策大致是：

```text
1. 输入多视角图像 + proprioception + language prompt
2. VLA 采样多个 base action chunks
3. edit policy 为每个 chunk 生成小修正
4. 得到 base chunks 和 edited chunks
5. critic / Q function 对所有候选打分
6. 执行 Q 值最高的 chunk 的前 C 步
7. 真实经验进入 replay buffer
8. 用 replay buffer 更新 Q、edit policy 和 VLA 相关组件
```

### VLA 生成 base action chunk

现代 VLA 通常一次输出多步动作：

```text
a_{t:t+H} = [a_t, a_{t+1}, ..., a_{t+H-1}]
```

其中：

- `H` 是 prediction horizon，一次预测多远。
- `C` 是 execution horizon / replan interval，执行多少步后重新规划。
- 通常 `C <= H`。

附录 D 中，EXPO-FT 每次决策让 base VLA 采样 8 个随机 action chunks：

```text
a_1, a_2, ..., a_8
```

这些候选可以理解为 VLA 对当前状态提出的 8 个短期动作方案。工程上通常会 batch 化生成，但论文重点是“每次决策采样 8 个候选”，不是把硬件并行作为算法 claim。

### Edit Policy

edit policy 不从零生成动作，而是对 VLA base action 做 bounded correction。

单步形式：

```text
ã = a + â
```

chunk 形式：

```text
ã_{t:t+C} = a_{t:t+C} + â_{t:t+C}
```

其中 edit 受限于一定范围，避免偏离 VLA 先验太远。

直观理解：

```text
VLA 给出大致合理方案；
edit policy 只做局部微调。
```

例如：

- 夹爪向右偏一点。
- 下压速度慢一点。
- 稍微延后闭合夹爪。
- 击球角度小幅调整。

### Edit Policy Loss

公式：

```text
L(pi_edit)
= - E[
    Q_phi(s_t, a_t + a_hat_t)
    - alpha * log pi_edit(a_hat_t | s_t, a_t)
  ]
```

训练时最小化这个 loss，等价于最大化：

```text
Q_phi(s_t, a_t + a_hat_t)
- alpha * log pi_edit(a_hat_t | s_t, a_t)
```

含义：

- Q 项鼓励 edit policy 输出能提高未来价值的修正。
- entropy 项鼓励策略不要太早塌缩到一个固定修正，保留探索。

这里的探索不是乱动，因为 edit 是 bounded 的，只在 VLA 给出的合理动作附近探索。

### OTF Policy

OTF 是 on-the-fly policy，不是单独存储的策略网络，而是在推理或 TD backup 时临时构造：

```text
1. VLA 采样 N 个 base actions
2. edit policy 生成 N 个 edited actions
3. Q function 给 base 和 edited candidates 打分
4. 选择 Q 最大的候选
```

公式：

```text
a* = argmax_{a in union_i {a_i, ã_i}} Q_phi(s, a)
```

附录 D 中：

```text
8 base chunks + 8 edited chunks = 16 candidates
```

最终执行 Q 值最高的那个 chunk。

### Critic / Q Function

EXPO-FT 的 critic 是 REDQ-style ensemble：

```text
10 个 Q-networks
```

训练 TD target 时：

```text
从 target ensemble 随机抽 2 个 Q
取 minimum
```

这样做是为了减少 Q overestimation。因为 Q-learning 中如果某个动作被偶然估高，argmax 会偏向它，进而放大错误。

### Chunk-level TD Learning

由于 VLA 执行 action chunk，EXPO-FT 的 transition 不是单步：

```text
(s_t, a_t, r_t, s_{t+1})
```

而是更接近：

```text
(s_t, a_{t:t+C}, r_t, s_{t+C})
```

chunk-level TD target：

```text
r_t + gamma * Q_target(s_{t+C}, next_best_chunk)
```

含义：

```text
当前 chunk 的价值
= 当前 chunk 得到的 reward
+ 执行完当前 chunk 后，下一 best chunk 的未来价值
```

### Human-in-the-loop Intervention

训练中，人类可以用 SpaceMouse 干预机器人动作。

关键点：

- 人类干预会直接覆盖 policy action。
- 实际执行的人类动作进入 replay buffer。
- 干预在训练早期更多，随着策略变强逐渐减少。

附录消融显示：

```text
无 HIL 也能最终到 30/30，
但需要更多 online steps。
```

所以：

```text
HIL 是 sample efficiency booster，
不是 EXPO-FT 成功的唯一来源。
```

## 训练系统

### Actor-Learner 结构

VLA 很大，推理、训练、真实机器人交互都耗时。EXPO-FT 将系统拆成：

```text
learner:
  负责 VLA training / inference、replay buffer、网络更新。

actor:
  负责与真实机器人交互、执行动作、收集状态、处理 human intervention。
```

可以同步或异步通信。异步可以提高吞吐，但需要更多 GPU 和更复杂调度。GPU 有限时同步可能更快。

### Vision Backbone

VLA 自带大视觉 encoder，但 critic 需要高频训练和评估候选动作，如果共享 VLA encoder 会太贵。

所以 critic 使用独立轻量 ResNet-50：

```text
ResNet-50 visual backbone
512-d image embedding
64-d proprio embedding
critic/edit MLP: 3 层，每层 256
```

这体现了系统分工：

```text
大 VLA 负责生成行为先验；
小 critic/edit 模块负责高频评估和局部修正。
```

### Base VLA 更新

EXPO-FT 默认不只是训练 edit policy，也会适配 base VLA。附录消融显示：

```text
冻结 base VLA 时，同样 interaction budget 下不能到 30/30。
```

说明 VLA 本体更新对 sample-efficient online fine-tuning 很重要。

但附录也说明：

```text
base VLA image encoder 在 RL 阶段冻结；
critic image features 继续学习。
```

所以“更新 VLA”不是无脑打开全部参数，而是受控适配。

## 实验设置

### 真实机器人任务

EXPO-FT 在 8 个真实任务上评估：

- Egg Flip：用铲子翻 3D 打印煎蛋，动态接触和工具使用。
- String Light Routing - Route I：挂第一个灯泡。
- String Light Routing - Route II：挂第二个灯泡。
- String Light Routing - Insert：插电源线让灯亮。
- Candy Scoop：用勺子舀糖并倒入目标容器。
- Cube Pick：大随机化范围下抓方块。
- Flower Insert：把花茎插入窄口瓶。
- Pool Shot：击球使黑球入袋且白球不入袋。

### 输入和控制

- 控制空间：末端 Cartesian velocity + gripper velocity。
- 控制频率：10 Hz。
- 视觉：side-view RGB + wrist-view RGB。
- 图像大小：224 x 224。
- 状态：机器人 proprioception。
- reward：稀疏二值成功奖励。
- 评测：每个任务 30 trials。

### Baselines

- SFT：只用 demonstration 做 supervised fine-tuning。
- HG-DAgger：人类纠正 + imitation learning，不优化 reward。
- DSRL：利用 frozen VLA / flow-diffusion prior，在 latent/noise space 或相关空间优化。
- HIL-SERL：传统 real-world RL + human intervention，但训练小 Gaussian policy，不微调 VLA。

## 主要结果

EXPO-FT 在 8 个任务上全部达到 **30/30**：

| Task | SFT | HG-DAgger | EXPO-FT | Online data |
|---|---:|---:|---:|---:|
| Egg Flip | 16/30 | 18/30 | 30/30 | 18 min |
| String Light Route I | 23/30 | 18/30 | 30/30 | 18 min |
| String Light Route II | 21/30 | 25/30 | 30/30 | 35 min |
| String Light Insert | 23/30 | 24/30 | 30/30 | 16 min |
| Candy Scoop | 22/30 | 28/30 | 30/30 | 20 min |
| Cube Pick | 22/30 | 26/30 | 30/30 | 14 min |
| Flower Insert | 14/30 | 24/30 | 30/30 | 14 min |
| Pool Shot | 23/30 | 14/30 | 30/30 | 18 min |
| Average | 20.5/30 | 22.1/30 | 30/30 | 19.1 min |

4 个任务子集上与 DSRL / HIL-SERL 对比：

```text
SFT:          18.8/30
HG-DAgger:   20.5/30
DSRL:        19/30
HIL-SERL:    5.5/30
HIL-SERL(M): 20/30
EXPO-FT:     30/30
```

结论：

- SFT 不够可靠。
- HG-DAgger 能利用人类纠正，但没有 reward optimization。
- DSRL 能利用 pretrained prior，但受 frozen/prior modes 限制。
- HIL-SERL 有 RL 和 HIL，但缺少 VLA 大先验。
- EXPO-FT 同时利用 VLA prior、RL、edit policy、Q selection 和 HIL。

## 附录关键结论

### Episode Time

附录 B.1 显示，随着 online training 进行，EXPO-FT 的 episode completion time 下降。

这说明策略不是仅仅“侥幸成功”，而是动作变得更高效、更平滑。

### Human Intervention 消融

无 HIL 和 0.5x HIL 最终也能收敛到 30/30，但需要更多 online steps。

结论：

```text
HIL 提高 sample efficiency，
但 EXPO-FT 的增益不是单纯来自人类遥操作。
```

### Replanning Length 消融

作者比较 `C=4,8,16`：

- `C=4` 和 `C=8` final performance 接近。
- `C=16` 表现更差。

解释：

```text
replan 太不频繁会降低 closed-loop correction 能力。
```

`C=8` 是主实验的计算成本和反应能力折中。

### Freezing Base VLA

冻结 base VLA 后，在同样 interaction budget 内达不到 30/30。

结论：

```text
只训练 edit policy 不够；
VLA 本体也需要任务适配。
```

### Visual Features for Edit Policy

edit policy 使用 critic 的 ResNet-50 features 收敛更快、更稳定。

其他选择也可最终到 30/30，但 critic features 是默认选择，因为轻量且稳定。

### Pretrained VLA Initialization

不用 pretrained VLA 也能最终到 30/30，但收敛更慢。

结论：

```text
pretraining 主要提升 sample efficiency，
不是最终成功的唯一必要条件。
```

### N-step Returns

不同 N-step return 会明显影响 critic learning 的速度和性能。主实验没有专门调这个超参，但它可能是重要性能因素。

理解：

```text
N 小:
  稳定，但稀疏成功信号传播慢。

N 大:
  成功信号传播快，但 target 方差更大。
```

## 详细训练设置

### 模型结构

- Base policy：`π0.5`
- 初始化：任务特定 LoRA SFT checkpoint
- 图像：224 x 224
- critic：REDQ-style ensemble，10 个 Q networks
- target value：随机抽 2 个 target Q，取 minimum
- action candidates：8 base chunks + 8 edited chunks
- action selection：deterministic top-Q，不是 softmax
- critic visual encoder：ResNet-50
- image embedding：512 维
- proprio embedding：64 维
- critic/edit MLP：3 层，每层 256
- base VLA image encoder：RL 阶段冻结
- critic image features：继续学习

### 全局超参

| Hyperparameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | 3e-4 |
| Discount `gamma` | 0.99 |
| Initial temperature `alpha_0` | 1.0 |
| Critic target update `tau_Q` | 5e-3 |
| Policy target update `tau_pi` | 1e-3 |
| Batch size | 64 |
| UTD | 20 |

### 任务特定超参

| Task | Edit Scale | Replan Steps C | Updates/Episode | Training Steps |
|---|---:|---:|---:|---:|
| Egg Flip | 0.2 | 8 | 4 | 10000 |
| String Light Route I | 0.05 | 8 | 4 | 10000 |
| String Light Route II | 0.05 | 8 | 4 | 20000 |
| String Light Insert | 0.05 | 4 | 3 | 9000 |
| Candy Scoop | 0.2 | 8 | 6 | 12000 |
| Cube Pick | 0.2 | 8 | 3 | 8000 |
| Flower Insert | 0.05 | 4 | 1 | 8000 |
| Pool Shot | 0.05 | 8 | 1 | 10000 |

规律：

- 精细任务使用小 edit scale：String Light、Flower Insert、Pool Shot。
- 需要更紧闭环反馈的任务使用更短 `C`：String Light Insert、Flower Insert。
- 动态或粗粒度任务允许更大 edit scale：Egg Flip、Candy Scoop、Cube Pick。

## 优势

### 方法层面

- 把 RL 限制在 VLA 动作附近，降低探索难度。
- 用 edit policy 而不是直接从零生成动作，保留 pretrained prior。
- 用 Q function 在 base 和 edited candidates 中选择，避免 edit policy 修坏时强行执行。
- 保留 action chunk 结构，而不是强行拆成单步动作。

### 实验层面

- 8 个真实机器人任务。
- 任务覆盖动态接触、精密插入、工具使用、长程灯串、视觉杂乱舀取等。
- 30/30 结果直接对齐部署可靠性。
- 附录有多项消融。

### 系统层面

- actor-learner 分离。
- replay buffer + high UTD 充分利用真实数据。
- critic 使用轻量 ResNet，避免高频调用大 VLA encoder。
- HIL 能加速但不是唯一成功来源。

## 局限

- 需要任务特定 success detector。
- 训练阶段仍有 human demonstrations、human interventions 和部分 human resets。
- 任务是实验室内可控任务，不是开放世界长期泛化。
- 系统复杂，复现成本高。
- VLA 在线训练和候选采样计算成本高。
- 30/30 很强，但每任务 30 trials 的统计规模有限。

## 复现难点

### 数据和环境

- 需要真实机器人、相机、任务物体、reset 机制。
- 每个任务都要设计 success detector。
- 需要收集少量 demonstrations。

### 训练细节

- `π0.5` 和任务 LoRA SFT checkpoint。
- Q ensemble 和 target Q。
- edit policy。
- candidate sampling 和 top-Q selection。
- replay buffer 与 UTD。
- HIL action override。

### 工程复杂度

- 机器人控制 loop。
- actor-learner 通信。
- GPU 推理和训练调度。
- 图像增强。
- 成功检测器。
- baseline 复现。

## 与 Real-Time EXPO-FT 的关系

EXPO-FT 解决：

```text
VLA 成功率不够高，如何用 RL 提升可靠性。
```

Real-Time EXPO-FT 进一步解决：

```text
VLA 推理慢，动作生成和执行之间有延迟，动态环境需要最新观察修正。
```

关系：

```text
EXPO-FT:
  VLA + edit policy + Q + chunk-level RL

Real-Time EXPO-FT:
  在 EXPO-FT 基础上加入 RTC / asynchronous generation / delay-aware correction
```

所以 EXPO-FT 是理解 Real-Time EXPO-FT 的前置论文。

## 是否值得精读

标签：**值得精读**

判断理由：

- 与 VLA、robot RL、post-training、sample-efficient online learning 直接相关。
- 方法结构清晰：VLA prior + edit policy + Q selection。
- 实验结果强：8 个真实任务全部 30/30。
- 附录提供了关键消融和复现细节。
- 对理解 Real-Time EXPO-FT 很关键。

## 提问与回答

### Q1：pretrained VLA 是什么意思？

A：pretrained VLA 是已经在大规模机器人 demonstrations 上训练过的视觉-语言-动作模型。它能根据图像、语言指令和机器人状态输出动作。EXPO-FT 不是从零训练机器人，而是在已有 VLA 能力上继续用 RL 提升可靠性。

### Q2：sample efficiency 是什么意思？

A：sample efficiency 是样本效率，指用尽可能少的真实交互数据学到高性能策略。机器人真实数据很贵，所以 EXPO-FT 强调用平均 19.1 分钟 online robot data 达到 30/30。

### Q3：replay buffer 是什么？

A：replay buffer 是经验仓库，存储机器人过去执行得到的 `(state, action, reward, next state)` 数据。EXPO-FT 从 buffer 中反复采样训练 Q function、edit policy 和 VLA 相关组件，因此能充分复用昂贵的真实机器人数据。

### Q4：Q function 的价值是什么？

A：Q function 估计在状态 `s` 下执行动作 `a` 后的未来累计回报。它不是只看当前 reward，而是判断这个动作是否会把机器人带向未来成功。

### Q5：TD learning 的数学依据是什么？

A：TD learning 来自 Bellman equation。正确的价值函数应满足：

```text
Q(s_t, a_t) = r_t + gamma * Q(s_{t+1}, a_{t+1})
```

TD loss 就是当前 Q 预测和 Bellman target 的平方误差。

### Q6：target critic 更新很慢，训练目标为什么反而更稳？

A：因为 TD target 如果也用快速变化的 online critic，会导致目标每次更新都剧烈变化。target critic 慢慢跟随 online critic，相当于低通滤波，让训练目标更平滑。代价是有滞后，但这正是稳定性和学习速度之间的折中。

### Q7：π0.5 采样 8 个 action chunks 是并行生成的吗？

A：算法上表示一次决策采样 8 个随机候选 chunk。工程上通常会 batch 化以共享视觉/语言编码和提高效率，但论文重点不是硬件并行，而是“每次决策有 8 个 base candidates”。

### Q8：选 Q 最高的 chunk 执行 C 步是什么意思？

A：系统有 8 个 VLA 原始 chunks 和 8 个 edit 后 chunks，共 16 个候选。critic 给每个候选打分，选 Q 值最高的一整段动作，然后连续执行其中前 `C` 个控制步。执行完 `C` 步后重新观察、重新规划。

### Q9：edit 模型生成频率是什么？

A：edit policy 通常每次 replanning 调用一次，为每个 base chunk 生成对应 edit chunk。它不是每个低层控制步都重新调用，而是在每个 decision point 生成一段修正。

### Q10：critic 是在线网络吗？

A：critic 主要包括 online critic 和 target critic。online critic 负责当前估计、动作评分和训练；target critic 是慢更新副本，主要用于构造稳定 TD target。

### Q11：H 和 C 有什么区别？

A：`H` 是 VLA 一次预测的总动作 horizon，`C` 是实际执行多少步后重新规划。通常 `C <= H`。普通 chunking 中往往只执行前 `C` 步，剩余部分可能被丢弃或作为冗余预测。

### Q12：EXPO-FT 和 RTC / Real-Time EXPO-FT 有什么区别？

A：EXPO-FT 主要解决 VLA 成功率不够高的问题；RTC / Real-Time EXPO-FT 进一步处理 VLA 推理慢导致的实时控制延迟。RTC 让 VLA 在当前动作执行期间异步生成下一 chunk，而 Real-Time EXPO-FT 用最新观察下的 edit policy 修正延迟带来的状态过时。

### Q13：human intervention 是不是 EXPO-FT 成功的主要原因？

A：不是唯一原因。附录消融显示没有 HIL 最终也能达到 30/30，只是需要更多 online steps。HIL 主要提高 sample efficiency，减少早期探索成本。

### Q14：为什么 frozen VLA 表现不如完整 EXPO-FT？

A：因为只训练 edit policy 不足以最快地改变 base action distribution。EXPO-FT 默认让 base VLA 也适配任务，消融显示这对同预算内达到 30/30 很重要。

### Q15：N-step return 为什么重要？

A：N-step return 决定 critic target 中真实往后看多少步 reward。N 小更稳定但稀疏奖励传播慢；N 大传播快但方差更高。附录发现不同 N 会明显影响学习速度和性能。

### Q16：为什么 edit 要 bounded？

A：bounded edit 限制修正幅度，让 RL 只在 VLA 已经合理的动作附近探索。这能保留 pretrained prior，减少离谱动作，提高真实机器人训练的安全性和样本效率。

### Q17：为什么同时保留 base action 和 edited action 给 Q 选择？

A：因为 edit policy 不一定总是有益。如果 VLA 原始动作已经很好，Q function 可以选择 base action；如果修正后更好，就选择 edited action。这提高了鲁棒性。

### Q18：EXPO-FT 的最大价值是什么？

A：它展示了一种 VLA post-training 范式：预训练 VLA 提供通用行为先验，在线 RL 针对真实任务成功率做可靠性提升，edit policy 和 Q function 则让这种提升在真实机器人数据有限的情况下变得可行。
