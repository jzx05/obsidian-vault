---
title: "Steering Your Diffusion Policy with Latent Space Reinforcement Learning"
aliases:
  - DSRL
  - Diffusion Steering
authors:
  - Andrew Wagenmaker
  - Mitsuhiko Nakamoto
  - Yunchu Zhang
  - Seohong Park
  - Waleed Yagoub
  - Anusha Nagabandi
  - Abhishek Gupta
  - Sergey Levine
year: 2025
venue: "Conference on Robot Learning (CoRL) 2025"
tags:
  - paper
  - robotics
  - reinforcement-learning
  - diffusion-policy
  - flow-policy
  - policy-steering
  - vision-language-action
  - online-rl
status: deep-read
date-read: 2026-10-01
url: https://arxiv.org/abs/2506.15799v2
pdf: "C:/Users/Administrator/Zotero/storage/C2U3C5R7/Wagenmaker 等 - 2025 - Steering Your Diffusion Policy with Latent Space Reinforcement Learning.pdf"
related:
  - "[[EXPO-FT]]"
  - "[[2026-SeeQ]]"
---

# DSRL：在扩散策略的潜噪声空间中做强化学习

> **一句话总结：** DSRL 不微调已经训练好的扩散 / flow policy，也不在动作输出后额外加 residual，而是学习一个新的噪声策略来选择扩散策略的初始噪声；扩散模型仍负责把噪声解码为动作。这样，RL 只优化一个小型 latent policy，通过前向调用冻结的基础策略完成行为改进。

## 输入覆盖范围

- **来源：** 本地 Zotero 附件 `C2U3C5R7` 中的 PDF。
- **覆盖级别：** 全文，26 页；包括方法、算法、在线 / 离线 / offline-to-online 实验、真机实验、π₀ 实验、局限和附录超参数。
- **补充核验：** 读取作者项目页以及两个公开实现仓库的 README，核对了公开代码、运行依赖、π₀ 实现和官方复现入口。
- **边界说明：** 以下结果来自论文和作者公开 README；没有在当前机器下载代码、运行训练或独立复现实验。论文正文中的曲线结果会按原文表述，只有表格中明确的成功次数或均值才做数值换算。

## 标题

**Steering Your Diffusion Policy with Latent Space Reinforcement Learning**

- 作者：Andrew Wagenmaker、Mitsuhiko Nakamoto、Yunchu Zhang、Seohong Park、Waleed Yagoub、Anusha Nagabandi、Abhishek Gupta、Sergey Levine。
- 论文版本：arXiv:2506.15799v2。
- 作者 README 将论文列为 **CoRL 2025**。
- 方法名称：**Diffusion Steering via Reinforcement Learning，DSRL**。
- 主要研究对象：已经通过行为克隆训练好的 diffusion policy、flow policy，以及预训练 generalist robot policy，特别是 π₀。

## 链接

- [论文 v2](https://arxiv.org/abs/2506.15799v2)
- [项目主页](https://diffusion-steering.github.io/)
- [DSRL 基础实现](https://github.com/ajwagen/dsrl)
- [DSRL for π₀ 的 JAX 实现](https://github.com/nakamotoo/dsrl_pi0)
- [论文 PDF](https://arxiv.org/pdf/2506.15799)

## 研究问题

### 1. 为什么不直接微调 diffusion policy？

行为克隆得到的机器人策略通常已有不错的动作先验，但部署到新场景后可能仍然失败。继续收集人工示范成本高，在线 RL 则通常需要大量真实交互。

对 diffusion policy 直接做 RL 微调还有额外困难：动作不是一次前向直接产生的，而是经过多步去噪过程生成。若把策略参数放进常规 policy gradient，需要穿过整条 denoising chain 反向传播，计算成本高、数值上也可能不稳定。

这篇论文的核心问题是：

> 能否冻结已有 diffusion / flow policy，只用少量在线或离线数据，在不反向传播穿过基础策略的情况下，快速改善它的行为？

### 2. 关键观察

对于 DDIM 或 flow matching policy，给定状态 $s$ 和初始噪声 $w$ 后，整个去噪过程是确定性的，可以写成：

$$
a=\pi_{\mathrm{dp}}^W(s,w),\qquad w\in\mathcal W=\mathbb R^d.
$$

因此，基础策略可以被看成一个从噪声空间到动作空间的变换器：

$$
\mathcal W\xrightarrow{\ \pi_{\mathrm{dp}}^W(s,\cdot)\ }\mathcal A.
$$

如果改变 $w$ 的分布，就可能改变基础策略生成的动作分布，而无需改变其网络参数。

## 核心方法

### 整体思路

标准 diffusion policy 是：

```text
状态 s
  ↓
w ~ N(0, I)
  ↓
冻结的 diffusion / flow denoising process
  ↓
动作 a
```

DSRL 改成：

```text
状态 s
  ↓
latent actor πW 选择噪声 w
  ↓
冻结的 πdp(s, w)
  ↓
动作 a
  ↓
真实环境获得 reward
```

训练的是 $\pi_W(s)$，不是原始 $\pi_{\mathrm{dp}}$。$\pi_{\mathrm{dp}}$ 的作用变成一个黑盒动作变换器 / 环境的一部分。

### 与已有方法的核心差异

| 方法 | 修改什么 | 是否需要基础策略梯度 | 是否能直接利用原动作空间离线数据 |
|---|---|---:|---:|
| 直接微调 diffusion policy | diffusion 网络参数或去噪过程 | 通常需要，代价高 | 视方法而定 |
| residual RL / action post-processing | 基础动作之后加修正 | 不一定 | 通常在动作空间学习 |
| DSRL-SAC | 在噪声空间直接运行 SAC | 不需要穿过基础策略反传 | 需要将环境包装成噪声动作空间 |
| DSRL-NA | 原动作空间 critic + 噪声空间 critic + latent actor | 不需要 | **可以**，是本文主力方案 |

DSRL 不是把扩散策略本身变成一个 RL policy gradient policy，而是在它外面包一层可以学习的噪声策略。

## 模型 / 算法要点

### 1. 把基础策略吸收到“潜动作 MDP”里

原始环境为：

$$
\mathcal M=(\mathcal S,\mathcal A,P,p_0,r,\gamma).
$$

DSRL 定义一个新的 MDP：

$$
\mathcal M^W=(\mathcal S,\mathcal W,P^W,p_0,r^W,\gamma),
$$
$$
P^W(\cdot\mid s,w)=P(\cdot\mid s,\pi_{\mathrm{dp}}^W(s,w)),
$$
$$
r^W(s,w)=r(s,\pi_{\mathrm{dp}}^W(s,w)).
$$

在这个新 MDP 中，RL 的 action 是噪声 $w$；环境内部先调用冻结的 diffusion policy 生成真实动作，再执行真实动作。

这个重写很重要：它说明 DSRL 并不是启发式地“调一个噪声”，而是把基础生成策略后的动作映射正式吸收到环境动力学中。

### 2. DSRL-SAC

最直接的实现是在 $\mathcal M^W$ 上运行 SAC：

- latent actor：$\pi_W(s)$，输出噪声空间中的动作分布；
- latent critic：$Q_W(s,w)$，评价选择某个噪声后得到的长期回报；
- 环境执行：$a=\pi_{\mathrm{dp}}^W(s,w)$。

它概念简单，适合在线交互。在线 replay 应记录发出的噪声及其 transition；而已有离线数据通常只记录原始动作 $(s,a,r,s')$，没有记录当时扩散策略使用的噪声 $w$，因此无法直接把普通离线数据当作 latent-space actor-critic 数据。

### 3. Noise aliasing：本文最重要的工程技巧

扩散策略的噪声空间通常比有效动作模式更大。可能存在不同的噪声 $w\neq w'$，使得：

$$
\pi_{\mathrm{dp}}^W(s,w)\approx\pi_{\mathrm{dp}}^W(s,w').
$$

这意味着许多噪声点可能是“动作等价”的。若某个动作 $a$ 已经在离线数据里出现过，则另一个尚未真实执行的噪声 $w'$ 如果也映射到接近 $a$ 的动作，就可以借助 $a$ 的价值估计来学习，而不必真的探索 $w'$。

作者把这种现象称为 **noise aliasing**。

### 4. DSRL-NA 的两个 critic

DSRL-NA 维护：

- 原动作空间 critic：$Q^A(s,a)$；
- 噪声空间 critic：$Q^W(s,w)$；
- 噪声空间 actor：$\pi_W(s)$。

#### 原动作空间 critic

先在普通动作空间中用 TD 学习：

$$
\mathcal L_{Q^A}
=
\mathbb E_{(s,a,r,s')\sim\mathcal B,
a'\sim\pi_{\mathrm{dp}}^W(s',\pi_W(s'))}
\left[
Q^A(s,a)-r-\gamma\bar Q^A(s',a')
\right]^2.
$$

这样，离线数据中的原动作可以直接训练 $Q^A$，在线数据也可以继续加入 replay buffer。

#### 噪声空间 critic

对 replay buffer 中的状态重新采样标准高斯噪声，并通过基础策略映射成动作：

$$
\mathcal L_{Q^W}
=
\mathbb E_{s\sim\mathcal B,,w\sim\mathcal N(0,I)}
\left[
Q^W(s,w)-Q^A(s,\pi_{\mathrm{dp}}^W(s,w))
\right]^2.
$$

这一步相当于把原动作空间 critic 的知识蒸馏回噪声空间。即便某个噪声从未在环境里执行，只要它生成的动作在 $Q^A$ 能评价的分布内，就能得到训练信号。

#### 噪声 actor

最后让噪声策略选择高价值噪声：

$$
\max_{\pi_W}\mathbb E_{s\sim\mathcal B}
\left[Q^W(s,\pi_W(s))\right].
$$

上面按主文 Algorithm 1 展示机制，省略了 terminal mask 等实现项。附录 C.1 明确说实际 DSRL-NA 还采用与 SAC 相同的熵项，不能把这个简化目标当作完整代码公式。

**为什么额外学习 $Q^W$？** 如果直接对 $Q^A(s,\pi_{\mathrm{dp}}^W(s,w))$ 求关于 $w$ 的梯度，就又需要穿过多步基础策略。DSRL-NA 用前向查询产生蒸馏标签，让可微的 $Q^W(s,w)$ 近似这个复合函数；更新 actor 时只需通过 $Q^W$ 反传，无需基础模型 Jacobian。

例如 $w_1,w_2$ 都映射到同一个“向右抓取”动作，原动作 critic 对这个动作的估值可同时监督两者。这不是伪造两条真实环境 transition，也不意味着相近动作的实际后果必然一样；收益仍取决于 $Q^A$ 的可靠性和映射的局部结构。

### 5. 为什么 DSRL-NA 可以处理离线数据？

普通离线数据记录的是：

$$
(s,a,r,s'),
$$

而不是：

$$
(s,w,r,s').
$$

DSRL-NA 不要求恢复历史噪声。它通过 $Q^A(s,a)$ 学动作空间价值，再把新采样的 $w$ 映射到动作 $a=\pi_{\mathrm{dp}}^W(s,w)$，最后查询 $Q^A$。这就利用了扩散策略的多对一或近似多对一映射。

作者进一步主张：如果基础 diffusion policy 就是在同一离线数据上训练的，那么它生成的动作天然倾向于数据分布，优化 $w$ 时最终动作仍受基础策略的行为先验约束。这是一种自然的保守性来源，但不能理解成对任意 $w$ 都输出分布内动作的理论保证：生成模型只在有限训练分布上拟合，极端噪声或未见状态仍可能产生分布外输出。附录 B 因此实际将 latent actor 限制在噪声盒子 $[-b_W,b_W]^d$，离线实验还逐任务调节 $b_W$。

### 6. DSRL 的访问权限

论文强调 DSRL 只需要：

1. 给定状态选择噪声 $w$；
2. 查询冻结基础策略 $a=\pi_{\mathrm{dp}}^W(s,w)$；
3. 在环境中执行动作并读取 reward / next state。

不需要：

- 访问基础策略权重；
- 访问去噪过程的中间 latent；
- 对整条 denoising chain 反向传播。

因此它可用于 proprietary policy 的 API-level adaptation。需要注意：训练一个可用的 DSRL actor 仍然需要访问模型的推理接口，并且真实机器人版本仍需要 reward、reset 和在线交互。

**概念接口与实际特征接口要区分。** 附录 C.4.2 的 WidowX actor / critic 使用基础策略预训练 ResNet 的图像特征；C.5 的 π₀ 真机 noise policy 使用本体状态、三相机 CNN 特征，以及 π₀ VLM 最后 token 的 2048 维隐藏特征。因此，算法不需要基础模型梯度 / 权重更新，但这些实验不能直接证明“只提供动作输出、不提供任何隐藏特征”的同等效果。

### 7. Action chunking 的处理

在线实验中，作者把整个 action chunk 当成一个 RL action，忽略 chunk 内部的中间观测；环境原始 timestep 统计仍按真实环境步数报告。

这对与其他 chunk-level RL 方法比较很重要，也意味着 DSRL 的 critic 并没有显式处理 chunk 内每一步的新观测。若把 DSRL 与 EXPO-FT、SeeQ 对比，必须统一：

- 一个 RL transition 对应一个 chunk 还是一个低层动作；
- reward 是 chunk 末端奖励还是 chunk 内累计奖励；
- chunk 执行期间能否提前停止或重规划。

此外，**latent 不自动等于低维**：标准 DSRL 的初始噪声维度通常与输出动作 / 动作块维度相同。它的优势主要是动作空间经过行为先验变换后更适合探索，以及冻结大模型；π₀ 使用的 32 维共享噪声才是额外的显式降维设计。

## 实验设置

论文覆盖五类实验：在线适应、纯离线适应、offline-to-online、真机单任务 / 多任务适应，以及 π₀ generalist policy 适应。

### 1. 在线模拟实验

- Robomimic：Lift、Can、Square、Transport 等任务。
- OpenAI Gym：Hopper-v2、Walker2D-v2、HalfCheetah-v2 三项运动任务。导航 / puzzle 等任务属于后面的 OGBench 离线实验，不能混算成在线 Gym 设置。
- 每项实验平均 5 个随机种子。
- 大多数任务使用 DSRL-NA；Transport 使用 DSRL-SAC。
- 对比 DPPO、IDQL、DQL 等直接适应 diffusion policy 的方法，以及 DIPO、QSM 等从头学习方法。
- 默认使用 DDIM sampling；部分基础 checkpoint 来自 Ren 等人的 diffusion policy 工作。

### 2. 离线实验

- OGBench，10 个 locomotion / manipulation 任务。
- 先用离线数据训练 flow policy，然后冻结它，再用同一离线数据训练 DSRL-NA。
- 对比 BC、IQL、REBRAC、IDQL、SRPO、CAC、FAWAC、FBRAC、IFQL、FQL 等。
- DSRL 使用 10 个 critics 做均值聚合，而多数 baseline 使用 2 个 critics；这是一个需要注意的容量差异。
- 表中 baseline 大多直接取自 Park 等人的 Flow Q-Learning 结果，而 DSRL 与 BC($\pi_{dp}$) 是作者重新跑的结果。
- DSRL 和 BC($\pi_{dp}$) 平均 4 个随机种子；Table 1 的 ± 表示 1 个标准差。在线曲线则是 5 个种子的均值与标准误，两者误差条不能直接等同。

### 3. Offline-to-online

- Robomimic Can 和 Square。
- offline 数据使用 Robomimic Multi-Human demonstrations。
- 对比 RLPD 与 CAL-QL。
- 重点观察预训练离线数据能否加速后续在线学习。

### 4. 真机单任务

- Franka Emika Panda。
- 任务：抓取立方体并放入碗中。
- 基础 diffusion policy 用 10 条人工示范训练。
- 在线训练约 3500 steps，约 40 episodes。
- 基础策略、RLPD、带人工干预的 RLPD、DSRL 都使用 0-1 稀疏成功奖励。

### 5. 真机多任务

- WidowX 250，6-DoF。
- 基础 DiT diffusion policy 在 Bridge V2 上训练；Bridge V2 包含超过 60,000 条遥操作轨迹。
- 任务：Pick-and-Place、Drawer Closing、Block Stacking。
- 每个任务约 100–150 episodes 的在线适应，评测次数为 Pick-and-Place 20 次、另外两项 10 次。

### 6. π₀ generalist policy

- π₀ 参数量约 3.3B，动作 chunk 长度 50，每步动作 32 维，总噪声 / 动作维度达到 1600。
- 仿真：Libero 与 AlohaTransferCube。
- 真机：Franka + π₀-DROID checkpoint。
- 真机任务：打开烤面包机、把勺子放到盘子上。
- 论文中使用 DSRL-SAC；对于 1600 维 chunk，不直接训练完整噪声向量，而训练单步噪声 actor / critic，并将同一个噪声复制到整个 chunk。

## 主要结果

### 1. 在线模拟：约 5–10 倍样本效率提升

论文 Figure 3 和 Figure 4 显示，在 Robomimic 与 OpenAI Gym 的在线适应实验中，DSRL 能达到接近最优的行为，并声称达到同等性能所需样本数比既有 diffusion-policy RL 方法少至少约 **5–10 倍**。

这里的证据主要是多任务学习曲线，而非一个统一的最终成功率表。不同任务使用的基础 checkpoint、action chunk、denoising step 和 DSRL 变体并不完全相同，因此“5–10 倍”应理解为论文实验范围内的样本效率观察，不应当外推成所有 diffusion policy 的固定倍率。

### 2. 纯离线 OGBench：约半数任务达到最好或接近最好

论文 Table 1 给出的 DSRL 均值结果如下。保留其 0–100 量级的 benchmark 得分和 ± 1 个标准差；表格未在 caption 中完整定义这些数字的归一化方式，本笔记不将它们换成真机成功次数，也不将它们称为原始累计 reward：

| 任务 | BC($\pi_{dp}$) | DSRL | 观察 |
|---|---:|---:|---|
| antmaze-large-navigate-singletask | 0 ± 0 | 40 ± 29 | 有提升，但方差大 |
| antmaze-giant-navigate-singletask | 0 ± 0 | 0 ± 0 | 失败边界，DSRL 无法凭空产生能力 |
| humanoidmaze-medium-navigate-singletask | 0 ± 0 | 34 ± 20 | 明显提升 |
| humanoidmaze-large-navigate-singletask | 0 ± 0 | 10 ± 12 | 有限提升 |
| antsoccer-arena-navigate-singletask | 0 ± 0 | 28 ± 9 | 有提升 |
| cube-single-play-singletask | 3 ± 3 | 93 ± 14 | 高水平 |
| cube-double-play-singletask | 0 ± 0 | 53 ± 14 | 明显提升 |
| scene-play-singletask | 0 ± 0 | 88 ± 9 | 高水平 |
| puzzle-3x3-play-singletask | 0 ± 0 | 0 ± 0 | 失败边界 |
| puzzle-4x4-play-singletask | 0 ± 0 | 37 ± 13 | 有提升 |

需要特别注意：作者在离线实验中使用 10 个 critic，而 baseline 通常使用 2 个；因此表中优势不能完全归因于“噪声空间”这一个变量。

### 3. Offline-to-online：离线数据约带来 2 倍样本效率

在 Can 和 Square 上，加入 Multi-Human 离线数据后，DSRL 达到相近性能所需的在线样本量约减少到原来的二分之一。论文报告标准的 RLPD 和 CAL-QL 在这些设置上没有学起来，而 DSRL 能利用离线数据继续加速在线改进。

这一结果支持 DSRL-NA 的设计：原动作空间 critic 让普通示范数据可以先参与价值学习，随后再蒸馏到 latent-noise actor。

### 4. 真机单任务：2/10 提升到 9/10

Franka 抓方块放入碗：

| 方法 | 成功次数 |
|---|---:|
| 基础 diffusion policy | 2/10 |
| RLPD | 0/10 |
| RLPD + 人工干预 | 0/10 |
| DSRL | **9/10** |

这是论文最清晰的真机样本效率结果之一：基础策略仅用 10 条人工示范，DSRL 在约 3500 个在线 steps 内明显改善；但样本数很小，单次成功 / 失败会造成 10 个百分点变化，不能替代多随机种子真机统计。

### 5. 真机多任务：100–150 episodes 内改善多个任务

在 WidowX Bridge V2 多任务策略上，论文 **Figure 7** 显示 DSRL 在 Pick-and-Place、Drawer Closing、Block Stacking 都能用约 100–150 episodes 的在线数据获得明显改进；RLPD 没有稳定提升，其中 drawer 任务部分评测点有成功。Figure 6 是任务照片；正文对此处 Figure 6 / 7 的引用存在互换，按实际图注区分。

这里正文没有给出每条曲线终点的完整成功次数表，因此应保守表述为“曲线显示显著改善”，不补写未经表格明确给出的精确百分比。

### 6. π₀ 仿真：大动作空间下仍能 steering

π₀ 的 action chunk 为 50 × 32 = 1600 维。DSRL 在 Libero 和 AlohaTransferCube 上使用 DSRL-SAC，并与 RESIP、V-GPS 比较。

- Libero：正文报告约从 20% 提升到接近 100%，声称约需 10,000 个 online samples；但 Figure 8 横轴是 $\times10^5$，接近高成功率的可见曲线位置为数万步量级，正文与图的预算口径不清楚一致。不能将“1 万”当作已核实的复现预算，需核对原始日志和 chunk / environment step 口径。
- AlohaTransferCube：曲线显示 DSRL 明显优于基础 π₀ 及两个 action post-processing baseline，但具体终点依赖图中曲线，正文没有给出一个固定表格数值。

其关键工程处理是将完整 chunk 噪声 $(w_1,\ldots,w_C)$ 简化成单步噪声 $w_{single}$，推理时复制到所有 chunk 位置。这个做法大幅降低了 actor / critic 的输入维度，但也限制了 latent actor 对 chunk 内时序结构的表达能力。

### 7. π₀ 真机：烤面包机 5/20 → 18/20

在 Franka 上使用公开的 π₀-DROID checkpoint：

| 任务 | π₀ | π₀ + DSRL |
|---|---:|---:|
| 打开烤面包机 | 5/20 | **18/20** |
| 把勺子放到盘子上 | 15/20 | **19/20** |

在线数据规模约为：烤面包机 80 episodes、约 11,000 steps；勺子任务 65 episodes、约 10,000 steps。

这是论文最接近 EXPO-FT 关注问题的证据：一个大型 generalist policy 可以通过较小的外部 RL wrapper 进行真机修正，而不必直接训练 3B 主模型。

### 8. 消融：noise aliasing 对样本效率重要

在 Robomimic Square 上，DSRL-SAC 也能学习，但达到相近性能大约需要 DSRL-NA 的 **2 倍样本**。这说明 DSRL-NA 的价值并不只是“能把离线数据接进来”，其噪声到动作的 aliasing 结构也实际帮助了在线样本效率。

其他消融结果：

- 基础策略规模改变时，多种规模都可以被 steering；更大的模型有时收敛更快。
- 基础策略训练数据质量降低时，初始表现变差，但在所测 Robomimic Can splits 中 DSRL 通常可以恢复；最差 split 的收敛速度和完成时间仍有损失，不能概括成任意低质量先验都可恢复。
- 基础策略训练 epoch 数从 3000、6000 到 9000 变化，对 DSRL 最终表现影响较小。
- 去噪训练步数和推理步数的变化，对 DSRL 表现几乎没有影响，至少在作者的 Robomimic 设置中如此。

## 结果是否充分支持 claim

### 支持较强的部分

- 在多个模拟 benchmark 上，DSRL 能有效利用已有 diffusion / flow policy 的行为先验进行适应。
- 真机单任务结果清楚地显示 DSRL 比直接从示范数据运行 RLPD 更有效。
- π₀ 仿真和真机结果说明该方法不只适用于小型单任务 diffusion policy。
- DSRL-NA 的原动作 critic + 噪声 critic 结构确实给出了利用普通离线动作数据的合理路径。

### 支持有限的部分

- “无需访问权重”成立于推理接口层面，但训练仍依赖高频调用基础策略。若 API 延迟高、调用收费或不可批量执行，实际成本可能很大。
- DSRL 的成功依赖基础策略本身具有可被 steering 的多样行为。论文没有给出一个可提前计算的 steerability 指标。
- 论文中的 offline baseline 并非所有条件完全匹配，DSRL 使用 10 critics，而 baseline 常用 2 个。
- 真机评估试验次数少，部分实验依赖作者自采环境与 reward / reset 流程，跨机器人、跨相机和跨任务的独立复现仍未知。
- π₀ 的 chunk 内噪声复制是有效的工程近似，但并不证明完整 1600 维噪声空间的更一般优化已经解决。

## 优势

### 方法层面

- **不改基础策略权重：** 适合冻结大型 VLA / diffusion policy，训练成本小很多。
- **不需要穿过 denoising chain 反传：** 只进行基础模型 forward query，避开扩散策略 RL 的主要工程障碍。
- **动作先验天然保留：** latent actor 的每个噪声都必须经过基础策略解码，输出仍受到原策略的动作结构约束。
- **可从离线动作数据启动：** DSRL-NA 通过原动作空间 critic 解决历史噪声未知的问题。
- **接口弱：** 在理想条件下，只需 query policy API，不需内部权重和中间 denoising states。

### 实验层面

- 覆盖在线、离线、offline-to-online、单任务、多任务、generalist policy 和真机。
- 同一个基本机制可作用于 diffusion policy 和 flow policy。
- 与 direct diffusion RL、offline RL、residual action steering 都有对比。

### 研究价值层面

DSRL 提供了一个很有用的抽象：**大型生成策略可以被看成可调用的 action decoder，而 RL 只学习如何选择 latent code。** 这个视角也适用于 VLA 的采样 token、flow latent、计划轨迹 latent 和其他生成式 policy 表示。

## 局限

### 1. Exploration 上限由基础策略决定

DSRL 能选的行为集合是：

$$
\{\pi_{\mathrm{dp}}^W(s,w):w\in\mathcal W\}.
$$

如果基础策略对正确行为的概率质量极低，或者不同噪声几乎都映射到同一个错误动作，那么 latent actor 只能在错误候选中优化。

这也是论文承认的根本限制：作者没有理论保证所有 diffusion policy 都 steerable，也没有给出部署前判断可提升空间的方法。

### 2. Noise aliasing 不是自动成立的定理

DSRL-NA 假设不同 $w$ 可以映射到相近动作，并借此把 $Q^A$ 的监督传播到未执行噪声。但 aliasing 的程度取决于：

- 基础 policy 的训练数据分布；
- 去噪网络的光滑性；
- 初始噪声尺度；
- state conditioning；
- action chunk 表示。

若不同噪声对应的动作实际差异很大，$Q^W$ 的蒸馏会变得更像对动作空间 Q 的近似回归，样本效率优势可能下降。

### 3. 无法自由重建噪声到动作的映射

DSRL 被限制在冻结映射能产生的动作集合中，不能像主模型微调那样改变解码器本身。它适合先验中有可用行为但随机采样不稳定的场景；若正确动作完全不在映射的可达集合中，则无法找到。不过“随机基础策略成功率为零”并不证明可达集合没有成功路径：OGBench 中多个 BC 得分为零的任务仍被 DSRL 改善，且 LIBERO 测试了基础 checkpoint 微调集之外的新任务。应区分**低概率但可达**与**根本不可达**，不能把冻结模型误读成只会重放原训练轨迹。

### 4. 仍然需要 reward、reset 和在线交互

DSRL 降低了 sample complexity，但并没有消除真实机器人 RL 的基本成本：

- 需要可计算的任务 reward；
- 在线版本需要真实 rollout；
- 失败后需要 reset；
- 需要处理安全约束和设备损耗。

作者自己也将自动 reward、进一步提高样本效率和减少 reset 列为未来方向。

### 5. Action chunk 的时间结构被压缩

把整个 action chunk 当作一个 RL action 可以降低决策频率和计算量，但也隐藏了 chunk 中间的状态变化。对于需要中途反应、碰撞恢复或高频纠错的任务，这种建模可能使 critic 学到较粗的价值。

### 6. 离线实验的对照存在容量差异

DSRL 的离线实验使用 10 个 critics 做均值聚合，而比较方法通常只有 2 个 critics。尽管这可能有助于稳定估值，但会增加参数量和计算量，不能把全部性能差异归因于 DSRL 的 latent-noise 设计。

### 7. π₀ 实验的单步噪声复制是强工程假设

对于 π₀，作者为了处理 50×32 维的 chunk 噪声，让一个单步噪声在整个 chunk 中重复。它能工作，说明 π₀ 的 latent space 存在一定结构；但它也限制了时间变化的噪声模式，可能无法覆盖所有需要 chunk 内非平稳修正的行为。

## 复现难点

### 数据与环境

1. 需要与论文匹配的 Robomimic、OpenAI Gym、OGBench、Bridge V2、Libero、Aloha 和 DROID / π₀ checkpoint。
2. 真机实验依赖 Franka、WidowX 或兼容硬件，以及相机、控制频率、任务物体和 reset 流程。
3. reward 定义很关键。多数真机实验使用稀疏 0-1 reward；错误的成功判定会直接改变 critic 学习结果。
4. 要严格处理 action chunk：论文训练 / 执行把 chunk 作为一个 action，但报告的 environment timestep 仍使用原始时间步。

### 训练细节

论文在线实验的公共配置包括：

| 配置 | 值 |
|---|---:|
| learning rate | 0.0003 |
| batch size | 256 |
| activation | Tanh |
| target entropy | 0 |
| target update rate | 0.005 |
| actor / critic layers | 3 |
| 并行环境 | 4 |
| 推荐 UTD | 通常至少 20 |
| 常用 latent action magnitude | 在线约 1–3；离线约 0.5–1.5 |

作者给出的实践建议：

- latent actor 和 critic 用较大的 MLP，常用 3 层、宽度最高到 2048；
- 对大多数任务重点调 `action_magnitude` 和 `utd`；
- 对 actor / critic 除最后一层外使用 layer norm；
- DSRL-NA 通常比 DSRL-SAC 更省样本，但 DSRL-SAC 在速度敏感场景可能更省计算；
- latent noise 应限制在 $[-b_W,b_W]^d$，避免基础 policy 遇到训练分布外的噪声。

### π₀ 工程要求

作者的 π₀ 复现 README 给出的路径是：

- Python 3.11.11；
- JAX CUDA 12；
- openpi 与 openpi-client；
- Libero；
- 真机实验使用远程 π₀ policy server；
- DSRL 本地训练可以在 RTX 3070 8GB 上运行，而 π₀ 推理部署在更高配置的远程机器。

这说明 DSRL 的显存优势主要来自**不在本地更新 π₀ 主模型**，不是说整个系统完全不需要大型推理服务器。

附录 Table 11 的关键配置：

| 配置 | LIBERO | AlohaTransferCube | π₀ 真机 |
|---|---:|---:|---:|
| actor learning rate | $10^{-4}$ | $10^{-4}$ | $10^{-4}$ |
| critic learning rate | $3\times10^{-4}$ | $3\times10^{-4}$ | $3\times10^{-4}$ |
| hidden size | 128 | 128 | 1024 |
| critic ensemble | 10 | 10 | 2 |
| gradient steps / update | 20 | 20 | 30 |
| 噪声幅度 $b_W$ | 1.0 | 2.0 | 2.5 |
| 生成动作块长度 | 50 | 50 | 10 |
| 实际执行动作数 | 20 | 50 | 10 |
| flow steps | 10 | 10 | 10 |

高 UTD 和 NA 蒸馏仍需多次基础模型前向查询，不能用“只训练小网络”推断训练时间一定很小；复现应同时测量环境样本数、gradient update 数、policy query 数、真实 wall-clock time。

### 复现代码状态

2026-10-01 核验到两个官方仓库：

- `ajwagen/dsrl`：Robomimic / Gym 的基础实现，基于 DPPO 和 Stable-Baselines3 fork；要求 Python 3.9、conda 和 diffusion policy checkpoints。
- `nakamotoo/dsrl_pi0`：π₀ 的 JAX 实现，支持 Libero、Aloha 和 Franka 真机；需要 openpi、JAX CUDA、Libero 以及远程 policy serving。

这比只有论文公式更有利于复现，但两个仓库的环境版本、依赖和 checkpoint 下载仍然是明显工程成本。

## 对当前研究的启发

### 1. 与 EXPO-FT 的关系：latent steering 是一种更轻量的 policy wrapper

关联阅读：[[EXPO-FT]]。

两者都关注“已有 VLA / generative policy 如何通过少量 RL 交互改善真实任务”，但更新对象不同：

| 维度 | DSRL | EXPO-FT |
|---|---|---|
| 基础策略 | diffusion / flow policy，可冻结 | 预训练 VLA，可在系统中继续微调 |
| RL 更新对象 | latent-noise actor | edit policy / VLA fine-tuning 相关策略组件 |
| 基础模型权重 | 不需要修改 | 可能直接或间接更新策略能力 |
| 候选来源 | latent actor 选择噪声，再由基础策略解码 | 基础 VLA / edit policy 产生动作候选，再由 Q 选择或修正 |
| 主要优势 | 无基础模型反传、低适配显存、保留 generative prior | 动作编辑和策略更新提供额外适配接口 |
| 主要限制 | 无法创造基础 policy 没有的行为 | 训练更复杂、更容易破坏预训练能力 |

一个直接的实验方向是：将 DSRL 作为 EXPO-FT 的 baseline 或前置阶段。先冻结 VLA，仅学习 latent / sampling wrapper；当 wrapper 已经提取出可用行为后，再比较是否值得启动 edit policy 或主策略微调。

### 2. 与 SeeQ 的关系：都利用固定策略，但优化接口不同

关联阅读：[[2026-SeeQ]]。

- SeeQ 从基础策略采样有限候选，用 Q 函数选择最高价值动作。
- DSRL 直接学习一个噪声策略，由它生成基础策略的输入，再产生动作。
- SeeQ 的 critic 重点解决长时程 / 子任务价值学习；DSRL 的重点是扩散策略动作空间的参数化和样本效率。
- 一个待验证的组合方向是让 DSRL 的 $Q^A$ 采用 SeeQ-style 子任务目标及文本条件化，再将该价值蒸馏给 latent actor；不是把现成 SeeQ 数值直接当 reward 或未经校准的 target。这样 latent actor 可从连续噪声空间提出动作，而非只在固定 $N$ 个候选中选择。这是研究建议，本文没有实验证明组合有效。

但组合时必须避免双重 bootstrap 误差：SeeQ 的子任务 Q 与 DSRL 的原动作 Q 如果目标边界不同，直接把一个当作另一个的 target 可能造成不一致。

### 3. 适合迁移到 EXPO-FT 的最小实验

固定同一个预训练 VLA、相同环境、相同 reward 和相同真实交互预算，比较：

1. base VLA 直接执行；
2. best-of-N Q steering；
3. DSRL-style latent / noise steering；
4. EXPO-FT edit policy；
5. latent steering 预训练后再接 edit policy。

额外记录：

- base policy 生成候选的多样性；
- 每个状态下动作候选的 pairwise distance；
- 不同噪声对应动作的 aliasing 程度；
- Q 排序准确率；
- 每次决策的 policy query 次数和延迟；
- 失败类型是“没有正确候选”还是“critic 选错候选”。

这样可以把 DSRL 的收益拆成三部分：候选空间改善、critic 估值改善、actor 选择噪声的改善。

### 4. 重要的可检验假设：先测 steerability，再决定是否做 RL

论文目前没有 steerability 指标。可以在训练前对每个状态采样 $K$ 个噪声，得到动作集合：

$$
\mathcal A_s=\{\pi_{\mathrm{dp}}^W(s,w_i)\}_{i=1}^K.
$$

测量：

- 动作方差 / 有效维度；
- 去重后的动作簇数量；
- 相近噪声到相近动作的局部 Lipschitz 关系；
- 已知成功动作附近的噪声密度；
- 不同噪声之间的动作 aliasing 比例；
- 随机 best-of-K 的成功率上界。

若 $\mathcal A_s$ 几乎没有多样性，DSRL 失败很可能不是 RL 算法问题，而是基础策略没有提供足够的可选行为。

### 5. 可作为边界案例：黑盒适应不等于能力扩展

DSRL 很适合先验动作集合有成功可能但采样不稳定的问题；若冻结映射根本不产生所需动作，则失去改善空间。这个区分对 VLA 微调实验尤其重要：先测随机噪声与优化噪声的候选覆盖，再判断失败来自先验限制还是 RL 优化问题，不能只根据 base success rate 为零下结论。

## 是否值得精读

- **标签：值得精读。**
- **判断理由：** 与 EXPO-FT、SeeQ 和 VLA / diffusion policy RL 直接相关；提出了一个清晰的策略更新接口，方法简单但能覆盖在线、离线、真机和 π₀ generalist policy；官方实现已经公开，适合进一步复现或作为 baseline。
- **最应该精读的部分：** 第 4.1 节的 latent-action MDP、第 4.2 节的 DSRL-NA 算法、第 5.5 节的 π₀ 实验，以及附录 C.5 的大 action chunk 处理。
- **阅读时最需要保持的边界：** DSRL 是利用基础策略已有行为做 steering，不是修改基础策略能力；成功前提是 policy steerable、reward 可得、失败可 reset。

## 论文定位总结

DSRL 的贡献可以压缩成下面三层：

```text
已有 diffusion / flow policy
        ↓  把初始噪声 w 当作 latent action
latent-action MDP
        ↓  DSRL-SAC 或 DSRL-NA
学习一个选择 w 的小型 policy
        ↓  通过冻结基础 policy 解码
低样本成本地改善机器人行为
```

它最有价值的不是“把噪声调得更好”这个表面技巧，而是提供了一个可泛化的设计范式：**将大型生成策略视为可调用的动作生成器，把 RL 优化移到更容易控制、更低成本的 latent interface。**

## 引用

```bibtex
@article{wagenmaker2025steering,
  author    = {Wagenmaker, Andrew and Nakamoto, Mitsuhiko and Zhang, Yunchu and Park, Seohong and Yagoub, Waleed and Nagabandi, Anusha and Gupta, Abhishek and Levine, Sergey},
  title     = {Steering Your Diffusion Policy with Latent Space Reinforcement Learning},
  journal   = {Conference on Robot Learning (CoRL)},
  year      = {2025}
}
```
