---
title: "Real-Time EXPO-FT 论文精读：Reinforcement Learning for Real-Time Vision-Language-Action Policies"
authors:
  - Perry Dong
  - Kuo-Han Hung
  - Dorsa Sadigh
  - Chelsea Finn
year: 2026
venue: arXiv
arxiv: "2609.18207v1"
published: 2026-09-16
date-read: 2026-09-29
status: read
reading-priority: 值得精读
tags:
  - paper
  - VLA
  - reinforcement-learning
  - real-time-control
  - action-chunking
aliases:
  - Real-Time EXPO-FT 论文精读
  - 实时 VLA 强化学习精读
url: "https://arxiv.org/abs/2609.18207v1"
pdf: "zotero://open-pdf/library/items/V7RUUSWX"
related:
  - "[[EXPO-FT]]"
  - "[[EXPO-FT Real-Time]]"
---

# Real-Time EXPO-FT：实时 VLA 强化学习论文精读

> [!abstract] 一句话总结
> **让慢 VLA 根据较早观测提出动作候选，让快 edit policy 在执行前根据最新观测修正候选，再由 Q 函数选择动作，并使 RL 训练中的时间对齐与部署一致。** 这篇论文的重点，是大模型存在推理延迟时，如何继续获得在线 RL 的可靠性收益。[^method]

## 输入覆盖范围

- **来源**：用户提供的 Zotero 本地 PDF，17 页，包括主文、参考文献和附录 A–F；另核对作者项目页、arXiv 条目和项目页链接的代码仓库 README。
- **覆盖级别**：全文。关键公式、方法图、表 I–IV 已结合 PDF 页面图像核对。
- **版本边界**：本笔记以本地 **arXiv:2609.18207v1，2026-09-16** 为准；网络信息查阅于 **2026-09-29**。没有运行作者代码，也没有复现实验。
- **方法名称**：Real-Time EXPO-FT。
- **表述约定**：“作者报告”指论文事实；“解读”指对方法的解释；“待核对”指原文中需要进一步确认的细节。
- **已有笔记**：[[EXPO-FT]] 提供基础框架背景；[[EXPO-FT Real-Time]] 可作为逐式阅读的补充。本篇作为新建的独立精读卡。

## 标题

**Reinforcement Learning for Real-Time Vision-Language-Action Policies**

中文可译为：**面向实时视觉—语言—动作策略的强化学习**。

作者为 Perry Dong、Kuo-Han Hung、Dorsa Sadigh、Chelsea Finn，来自 Stanford University。前两位作者共同一作。版本与作者信息见论文首页和 arXiv。[^metadata]

## 链接

- [Zotero 中打开论文](zotero://open-pdf/library/items/V7RUUSWX)
- [arXiv v1](https://arxiv.org/abs/2609.18207v1)
- [作者项目主页及机器人演示](https://pd-perry.github.io/real-time-expo-ft/)
- [项目主页链接的实现仓库：pd-perry/expo-ft](https://github.com/pd-perry/expo-ft)
- 本地原文：`C:\Users\Administrator\Zotero\storage\V7RUUSWX\Dong 等 - 2026 - Reinforcement Learning for Real-Time Vision-Language-Action Policies.pdf`

代码状态：查阅时官方链接的 README 明确覆盖 EXPO-FT 和 Real-Time EXPO-FT，并列出 RTC 监督训练、实时 learner 和配置入口。这里仅确认公开入口及 README 内容，**不等同于已核验训练数据、全部任务配置与 checkpoints 均完整可用**。[^code]

## 研究问题

### 1. VLA “算出来的动作”可能已不适合执行时的世界

假设机器人在时刻 $t$ 看到了一个运动中的物体，VLA 用这张图推理。在推理结束的 $t+d$ 时刻，物体已经移动。即使动作对旧观测非常合理，真正执行时仍可能抓空。动态抓取、接物、平衡和踢球都会放大这种误差。论文将这一问题称为旧观测与执行状态之间的分布偏移。[^problem]

延迟还影响训练：critic 的 next-action target 如果使用了部署时拿不到的“新鲜 VLA 观测”，就会把一个比实际执行策略更理想的动作分布用于价值学习。**环境状态、基础动作生成时刻、编辑时刻、实际执行窗口必须对齐。** 这是理解该方法比“加一个异步线程”更深的一层。

### 2. RTC 已经异步了，为什么还需要本文？

RTC 用即将执行的旧动作前缀作为条件，让 VLA 在后台预测后续动作，使两个 chunk 能连续衔接。但 VLA 仍只能根据启动推理时的观测进行预测；等待期间的随机扰动不一定可预测。

本文再增加一层反馈：候选已经生成后，快速模块读取最新观测，修正并重新评分。对比关系可以概括为：

| 机制 | 直接处理的问题 | 仍存在的边界 |
|---|---|---|
| 预训练 VLA | 提供表达能力强的动作先验 | 推理慢，执行时观测可能过期 |
| RTC / prefix conditioning | 异步生成时与已承诺动作保持衔接 | 无法直接看到推理期间出现的新扰动 |
| EXPO 的 edit + Q selection | 在先验附近通过 RL 改进动作 | 若都在旧观测上算好，仍会过期 |
| Real-Time EXPO-FT | 将 edit 和 Q selection 放到最新观测上，并对齐训练时序 | 快模块计算、chunk 开环长度和残差幅度仍有限 |

来源：§III、§IV；最后一列的总体归纳为解读。[^method]

## 核心方法

### 1. 两种时间尺度、三项决策职责

![[90-Attachments/Real-Time-EXPO-FT-2026/Real-Time-EXPO-FT-Figure2-method.png]]

*原论文 Figure 2，PDF 第 4 页。左侧是部署中的异步生成与同步编辑，右侧是训练 backup 的可选噪声预筛选。*

| 模块 | 读取什么 | 输出什么 | 什么时候运行 |
|---|---|---|---|
| Base VLA $\pi_{\mathrm{VLA}}$ | 较早观测 $s_t$、已承诺动作 prefix、随机噪声 | 多个完整动作 chunk | 后台慢推理 |
| Edit policy $\pi_{\mathrm{edit}}$ | 最新观测 $s_{t+d}$、待执行动作窗口 | 有界动作增量 | 候选准备好、切换 chunk 时 |
| Action critic $Q$ | 最新观测、原始或编辑后的动作窗口 | 候选价值 | 编辑后快速选择 |
| Noise critic $Q^{\mathrm{dn}}$ | backup 中的状态条件和候选噪声 | 噪声候选评分 | learner 的 Bellman backup |

关键是**信息到达的时刻不同**，而不只是大小模型的参数量不同。VLA 提供丰富候选，小模块利用新信息修正；action critic 使在线 reward 能影响实际动作选择。[^method]

### 2. 正确理解时间轴

用 $H$ 表示预测长度，$C$ 表示一次实际执行的窗口长度，$d$ 表示 VLA 推理延迟的控制步数。下文 $a_{u:v}$ 采用半开区间，包含 $u$ 到 $v-1$ 共 $v-u$ 个动作。

```text
时刻 t                         时刻 t+d                       时刻 t+d+C
读取旧观测，启动 VLA            读取最新观测，edit + Q 选择       执行窗口结束
|-------- VLA 推理 ------------|
|-------- 执行已承诺 prefix ----|--------- 执行选中的 C 步 --------|
```

下一轮 VLA 要在当前执行窗口还剩 $d$ 步时提前启动，使它在下一次切换时完成。已经承诺给下一轮的 prefix 与实际执行的动作必须一致。

真机参数是 $H=16,C=8$，通常 $d=5$，动态抓取 $d=3$。基础候选中先固定前 $d$ 步，再取 $[d,d+C)$ 作为待执行部分。由这种截取方式可知需要 $d+C\le H$；论文问题设定还假设 $1\le d\le C$。[^method][^train]

> [!important] 30 Hz 不等于每秒编辑 30 次
> 真机每秒发送 30 次底层控制指令，但附录描述 edit / Q selection 在 replan boundary 对整个 $C=8$ 步窗口运行。固定此配置时，名义重规划频率是 $30/8=3.75$ Hz，一个窗口约 267 ms。不要把它理解为每个控制步都基于新图像重新编辑。这个频率是根据论文参数计算的。[^train]

### 3. 与 EXPO-FT 的真正差异

Edit policy、有界残差、原始候选与编辑候选共同参与 Q 选择，都继承自 EXPO / EXPO-FT。本文新增价值主要在于：

1. **推理分工**：旧观测用于慢生成，最新观测用于快编辑及选择。
2. **延迟一致的训练**：next action 的生成也使用它在真实调度中能够访问的较早观测和 prefix。
3. **系统与任务验证**：在动态任务和显式延迟条件下验证少量在线 RL 的收益。
4. **训练效率设计**：用噪声级预筛选降低多候选 Bellman backup 的生成成本。

这里的第 4 项基于既有 noise-filtering 思路，不能把整套框架内每个组件都写成本文首次提出。[^method][^noise]

## 模型 / 算法要点

### 1. 候选生成、编辑、选择：式（4）—（6）

在 $t$ 时刻，已承诺 prefix 为 $p_t=a^{\mathrm{prev}}_{t:t+d}$。对第 $i$ 个噪声样本：

$$
a^i_{t:t+H}=\pi_{\mathrm{VLA}}(s_t,p_t,\epsilon^i),\qquad \epsilon^i\sim p(\epsilon).
$$

取待执行窗口 $b^i=a^i_{t+d:t+d+C}$。在 $t+d$ 时刻读取新观测后：

$$
\hat b^i\sim\pi_{\mathrm{edit}}(\cdot\mid s_{t+d},b^i),\qquad
\tilde b^i=b^i+\hat b^i.
$$

最后选取：

$$
b^*=\arg\max_{b\in\bigcup_{i=1}^{N}\{b^i,\tilde b^i\}}
Q_\phi(s_{t+d},b).
$$

以上用 $b$ 简化原式记号。**保留未经编辑的候选**，允许 critic 认为原动作更好时直接选择原动作；这降低“强制执行错误修正”的风险，但不能保证 critic 一定选对。正文式（6）写 $Q_\phi$，实际真机实现的附录说明使用 target Q ensemble 中随机抽取两个 Q 的最小值来排序。[^method][^train]

真机 $N=32$，每个 base chunk 采样一次 edit，因而有 **32 个原始 + 32 个编辑候选**。VLM 的公共前缀计算在噪声候选间共享，不能把这理解为完整视觉语言主干独立跑 32 遍。[^train]

### 2. Edit policy 如何被训练：式（8）

把 $a$ 简写为一个执行窗口，其损失为：

$$
\mathcal L_{\mathrm{edit}}
=-\mathbb E\left[
Q_\phi(s,a+\hat a)
-\alpha\log\pi_{\mathrm{edit}}(\hat a\mid s,a)
\right].
$$

- $Q$ 项鼓励产生高回报动作；熵项鼓励一定程度的探索。
- 输出为 tanh-squashed Gaussian，再乘任务特定 edit scale；真机通常 0.1，踢球 0.05。
- 编辑维度为 $D=C\times7=56$，这是对整个执行窗口的修正。
- Dynamic Picking 将旋转维度的 edit 置零，只修正平移及夹爪。
- Edit 使用 critic 的视觉 embedding、状态 embedding 和 base action；无需把 Q 的梯度穿过大 VLA 的生成过程。

来源：式（8）、附录 E。Edit scale 是动作表示中的尺度，不能未核对归一化就直接解释为米、弧度或物理速度。[^method][^train]

### 3. Critic 为什么要学习整个 chunk：式（9）

原文形式为：

$$
\mathcal L_Q=
\mathbb E\left[
\left(r_t+\gamma Q_{\phi'}(s_{t+C},\tilde a^*_{t+C:t+2C})
-Q_\phi(s_t,a_{t:t+C})\right)^2
\right].
$$

一个 decision transition 跨越 $C$ 个控制步，而不是一个控制步。若从逐步折扣 $\gamma_{\mathrm{step}}$ 出发，一个更显式的通用展开是：

$$
R_t^{(C)}=\sum_{j=0}^{C-1}\gamma_{\mathrm{step}}^j r_{t+j},
\qquad
y_t=R_t^{(C)}+\gamma_{\mathrm{step}}^C(1-\mathrm{done})
Q_{\phi'}(s_{t+C},\tilde a^*).
$$

**第二个公式是用于解释时间跨度的展开式，不是原文式（9）的逐字抄写。** 原文简式没有展开奖励聚合与终止 mask；附录 baseline 描述提到了逐步 $\gamma$ 与 chunk $\gamma^C$ 的区别。复现时要核对 replay processor 的 reward window、done 和 discount，不能直接照着简式把每个 8 步窗口当作单步折扣。[^method][^train]

真正关键的索引：为了构造 $t+C$ 开始的下一段动作，VLA 必须使用 **$s_{t+C-d}$**，因为在真实系统里推理要提前 $d$ 步启动；而 edit / action Q 使用 **$s_{t+C}$**。如果 backup 的 VLA 直接读 $s_{t+C}$，就偷看了部署阶段慢模块无法及时获得的信息。[^noise]

### 4. Noise filtering：式（10）—（11）

完整 backup 对每个训练样本解码 32 条 VLA 候选很贵。论文的可选方案是：

1. 采样 32 个高斯噪声，轻量 noise critic 先评分。
2. 留下最高分噪声，只做一次 VLA 解码。
3. 根据最新 next-state 对解码动作采样一次 edit。
4. Target action Q 在原动作和编辑动作之间选优，构造 TD target。
5. 用 action Q 的 stop-gradient 目标监督 noise critic。

可将核心操作写为：

$$
\epsilon^*=\arg\max_{i\in[N]}Q^{\mathrm{dn}}_\psi(s_{t+C-d},\epsilon^i),
$$

$$
b=\left[\pi_{\mathrm{VLA}}(s_{t+C-d},p_{t+C-d},\epsilon^*)\right]_{d:d+C},
\qquad
b^*=\arg\max_{b'\in\{b,b+\hat b\}}Q_{\phi'}(s_{t+C},b').
$$

这减少的是 **backup 中完整 VLA 解码的候选数**；不能直接宣称整套训练加速 32 倍，也不能据此声称机器人 rollout 仅用一个候选。附录明确说明 rollout 仍用完整的 32+32 候选。Noise critic 有两个网络，采用回归监督，不另建 target network。[^noise][^train]

### 5. 大 VLA 是否也在更新：式（7）

**会更新，但 VLA 的训练目标仍是 prefix-conditioned flow-matching / behavior cloning。** 直接利用 critic 梯度做策略改进的是 edit policy；真机 VLA 再从演示和成功在线轨迹中学习改进后的行为。[^train]

RTC 训练时将一个 action chunk 切为：

- **Prefix**：保持干净，设 flow time 为 1，表示这部分动作已经承诺。
- **Postfix**：加噪声，计算 flow-matching 损失。
- **Loss mask**：前 $d$ 个位置不算 BC loss。

真机 SFT 阶段随机采样 prefix 长度；在线阶段按部署延迟固定 prefix，episode 第一个 chunk 用 $d=0$。仿真则继续随机采样 $d\in\{0,\ldots,4\}$，且 base BC 使用全部在线和演示数据，**不限制为成功 episodes**。这是两套实验中很容易混淆的区别。[^sim][^train]

真机基础模型为 $\pi_{0.5}$，语言骨干采用 `gemma_2b_lora`、action expert 为 `gemma_300m_lora`。附录还说明 SigLIP 等视觉模块可训练，因此不宜简化成“VLA 完全冻结”或“只训练语言 LoRA”。[^train]

### 6. 总体训练流程

```text
收集任务演示，定义成功检测器
    → prefix-conditioned SFT，先得到约 30% 或更高成功率的初始化
    → 用演示初始化或混合采样 replay
    → 按真实延迟时序执行候选生成、最新状态编辑及 Q 选择
    → 收集 reward、终止信息及训练所需的时序观测/动作
    → episode 边界运行 learner 更新
        critic：chunk-level TD
        noise filter：回归 action critic 的目标
        edit：Q 最大化 + 熵
        base VLA：prefix-conditioned BC
    → 在相同延迟条件下评估最终 checkpoint
```

此流程是对主文与附录的归纳，具体 replay 字段与调度要以代码为准。[^method][^train]

## 实验设置

### 1. 仿真：验证延迟下的算法机制

| 项目 | 论文设定 |
|---|---|
| Benchmark | Kinetix，10 个动态任务 |
| 输入 | symbolic / vector state；**这里没有 VLA，也没有图像语言输入** |
| 基础策略 | 每任务预训练 state-based flow policy |
| 数据预算 | 离线预训练 1M transitions；在线 100k environment steps |
| 动态扰动 | 高斯 action noise，标准差 0.1 |
| Chunk | $H=8,C=4,d=4$；RLPD 用 $d=0$ |
| 解码 | rollout / backup 使用 10 步 Euler denoising |
| 评估 | RL：4 seeds × 每环境每 seed 100 trials；BC / RTC：各 512 episodes |
| 指标 | episode-solved 成功率 |

仿真实验主要支持“延迟感知的候选生成与快修正有效”，不能单独支持“视觉语言理解泛化增强”。[^sim]

### 2. 真机：验证实时 VLA 在线适应

| 任务 | 所需能力 | $d$ | $C$ | Edit scale |
|---|---|---:|---:|---:|
| Dynamic Picking | 抓取旋转盘上的运动物块 | 3 | 8 | 0.1 |
| Ball Balancing | 调整盘子，让球留在中心附近 | 5 | 8 | 0.1 |
| Object Passing | 接住另一机械臂传递的物体 | 5 | 8 | 0.1 |
| Soccer Kicking | 避开移动防守者，将球踢入球门 | 5 | 8 | 0.05 |

统一为 DROID 控制设置、30 Hz、7 维末端/夹爪动作、$224\times224$ 图像。一般使用侧视图和腕部图；**Ball Balancing 特例使用外部相机的三帧堆叠**。奖励为成功检测器触发的稀疏二值信号，超时视作失败。评估成功由人类观察者独立核验。[^real][^train]

额外状态输入值得注意：Ball Balancing 的快模块可读球位置、速度和盘中心；Soccer Kicking 可读防守者位置、速度。这些量由成功检测相关观测管线提供，不是外部 motion capture，但仍属于任务特定感知处理。附录说明 DSRL、RLPD 的 critic 也获得相同 privileged state dimensions；未做去掉这些量的完整消融，所以不能把收益全部归因为纯 RGB 端到端学习。[^real]

### 3. 延迟与预算口径

- 作者报告服务器上的 VLA 推理约 **67 ms**。
- 除 Dynamic Picking 外，另注入 **100 ms** 延迟，得到约 **167 ms** 条件；这些任务设置 $d=5$。
- Dynamic Picking 不额外加 100 ms，配置 $d=3$。
- 每任务在线交互数据**最多 10 分钟**；表 I 的停止规则是达到此上限或其中一个方法评估达到 30/30。
- 不包含前期演示、SFT 的全部成本，不能视为从零训练总共只用 10 分钟墙钟时间。
- 训练 rollout 无人工动作接管；仍有演示采集、任务相关 reset 和人工评估，因此不是整个流程无人参与。

正文与附录对 wall-clock 和离散 chunk delay 的表述存在需要对齐的地方，详见下文“原文中的复现疑点”。[^real][^train]

### 4. Baselines 与额外分析

对比 SFT / BC、RTC、RLPD、DSRL、DSRL+RTC、EXPO-FT、EXPO-FT+RTC。RLPD 用轻量 Gaussian actor，DSRL 学噪声空间策略；EXPO-FT+RTC 是判断本文“执行前最新观测修正”价值的重要对照。额外分析包括不同延迟、不同接物速度，以及同 training compute 下有无 noise filtering。[^results][^noise]

## 主要结果

### 1. 真机：重点看与最强实时 RL baseline 的差距

表 I 的主要结果如下，每格为成功次数 / 30：

| 任务 | SFT | SFT+RTC | RLPD | DSRL+RTC | EXPO-FT+RTC | 本文 |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic Picking | 19/30 | 22/30 | 0/30 | 25/30 | 24/30 | **30/30** |
| Ball Balancing | 8/30 | 12/30 | 12/30 | 15/30 | 23/30 | **28/30** |
| Object Passing | 10/30 | 22/30 | 0/30 | 23/30 | 27/30 | **30/30** |
| Soccer Kicking | 13/30 | 16/30 | 6/30 | 17/30 | 26/30 | **28/30** |
| 平均 | 12.5/30 | 18/30 | 4.5/30 | 20/30 | 25/30 | **29/30** |

来源：表 I，PDF 第 8 页。这里选取主要对照列；完整表还包括不带 RTC 的 DSRL 和 EXPO-FT。[^results]

按表中精确次数计算：

- 相比 SFT：$41.7\%\rightarrow96.7\%$，即摘要四舍五入后的 **42% → 97%**，增加 **55.0 个百分点**。
- 相比 SFT+RTC：$60.0\%\rightarrow96.7\%$，增加 **36.7 个百分点**。
- 相比 EXPO-FT+RTC：$83.3\%\rightarrow96.7\%$，增加 **13.3 个百分点**。

**解读**：对于“相比已有异步 RL 还提升多少”，最后一项比“42% → 97%”更直接。四任务总计是 116/120 次成功；但不要将不同任务的合计当成单一同分布任务的可靠性估计，也不能由两项 30/30 就断言真实成功概率为 100%。

### 2. 仿真：平均优势明显，“10/10 最优”要加限定

| 方法 | 推理延迟 | 平均成功率 |
|---|---:|---:|
| BC | 0 | 90.7% |
| RLPD | 0 | 81.4% |
| BC | 4 | 55.2% |
| RTC | 4 | 80.0% |
| DSRL | 4 | 61.7% |
| DSRL+RTC | 4 | 76.1% |
| EXPO-FT | 4 | 74.9% |
| EXPO-FT+RTC | 4 | 81.7% |
| Real-Time EXPO-FT | 4 | **96.2%** |

数值照录原表平均行。本文相较 EXPO-FT+RTC 提高 **14.5 个百分点**；相较无延迟 RLPD 提高 **14.8 个百分点**。不能据此单独断言“延迟模型优于所有无延迟版本”，因为论文没有给出每个方法完整、配对的无延迟最优配置。[^sim]

![[90-Attachments/Real-Time-EXPO-FT-2026/Real-Time-EXPO-FT-TableII-simulation.png]]

*原论文 Table II，PDF 第 13 页，保留原始表注以便核对标粗规则。*

> [!warning] 摘要的 “10/10 best” 并非逐任务严格第一
> 表 II 明确规定：达到该任务最佳 RL 成功率 **0.95 倍**的方法都标粗，BC / RTC 不参与此标粗比较。本文 10 项均进入这一范围，但 Cartpole Thrust 是 98%，EXPO-FT 是 99%；Hard Lunar Lander 是 94%，EXPO-FT 是 95%；Chain Lander 是 92%，DSRL+RTC 是 96%。按表中显示值，本文在 RL 方法中 7/10 项严格最高，10/10 项处于作者定义的近最佳范围。**“全任务近最佳、平均最好”比“每一项都第一”更忠实于表格。**[^sim]

### 3. 其他证据支持到哪里

- **变化的 delay**：H17 Unicycle 上，在不同 $d$ 条件下训练并评估，本文曲线较稳。不能解读成“同一个固定 checkpoint 无需训练即可泛化到任意 delay”。
- **变化的物体速度**：Object Passing 测了 $0.5\times$、$0.75\times$、$1.0\times$、$1.25\times$ 速度，本文在所测范围内保持较高成功率；这不是任意速度或任意动力学的保证。
- **Noise filtering**：Figure 7 支持同 training compute 下的学习效率收益；没有给出可以直接引用的完整系统墙钟加速倍数。

来源：Figure 6、§V-D、附录 A、Figure 7。图中未提供精确数值表的点，本笔记不从曲线估造小数。[^results][^noise]

## 优势

### 方法层面

**把快反馈放到最有价值的地方。** VLA 不必为每个新观测完整重算；编辑和选择利用了生成完成后的新增信息。对物体运动不可完全预测的任务，这个结构有明确动机。

**与现有强先验和 off-policy RL 兼容。** 基础模型负责行为分布，edit / Q 负责局部改进，成功轨迹再用于 base BC，避免把所有优化压力都放到大生成模型的可微采样链上。

### 实验层面

有带延迟 / 无延迟、带 RTC / 不带 RTC 的多种对照，并同时报告动态仿真和四项真机任务。最有价值的实证是：相比 EXPO-FT+RTC，真机和仿真的平均结果仍有提升，而不仅仅比未做 RL 的 SFT 更好。[^results][^sim]

### 研究价值层面

该文把**计算延迟下的信息可用性**纳入策略设计与训练，适合用作研究“模型容量、动作先验和控制反应速度如何协同”的具体案例。以上优势是基于论文证据的分析，不构成跨任务的性能保证。

## 局限

1. **真机证据范围有限。** 只有四项任务、每任务 30 次最终评估；表 I 没有类似仿真的跨 seed 均值和误差条。较高成功率支持可行性，尚不足以证明长期部署可靠性。
2. **样本效率依赖较好的初始化。** 在线 RL 前需任务演示和 SFT，主文建议先有约 30% 或更高成功率。对几乎零成功、先验完全不覆盖的任务，稀疏奖励和有界 edit 未必能启动有效学习。
3. **仍存在开环窗口。** 编辑后会执行 $C$ 步；窗口内部发生的新扰动仍可能无法及时纠正。增大 $C$ 有助于容纳慢推理，但也增加盲区。
4. **最新观测不等于充分状态。** 图像可能无法揭示速度、接触力等隐变量；Ball Balancing 使用帧堆叠及额外速度量本身说明历史信息仍有作用。
5. **任务专用工程未消失。** 成功检测器、额外状态量、reset、edit mask 和不同 replay 配置均影响复现；没有完整消融分离各项贡献。
6. **比较不完全是算力匹配。** 主文说明 RLPD / DSRL 异步高频更新，EXPO 系列按 episode 更新。附录还涉及不同网络、数据使用和调度，因而应同时看实际计算成本及交互效率。
7. **部署延迟范围有前提。** 论文假设 $d\le C$；延迟长尾、网络抖动、候选不能按时准备好时的队列处理没有被正文充分验证。

第 1、2、5、6 项基于实验与附录描述；其余主要是由方法结构推导的可能失败场景，不能写成已观察到的实验失败。[^problem][^real][^train]

### 原文中的复现疑点

| 位置 | 需要注意的表述 | 阅读 / 实现建议 |
|---|---|---|
| §IV-B 的 Markovian claim | 文中称编辑使用新观测后组合策略保持 Markovian；但候选分布依赖旧观测和在途 prefix | 这不是严格证明。若要建模，应把候选、队列和相关历史纳入增广状态；不能把环境转移的 Markov 性和策略对历史的依赖混为一谈 |
| 式（7） | 写 $A^\tau=\tau A+(1-\tau)\epsilon$，target 却为 $\epsilon-A$ | 该插值对 $\tau$ 的导数是 $A-\epsilon$；可能涉及反向积分约定或符号不一致，需连同 sampler 的时间方向核对，不能直接断言代码错了 |
| 式（9） | chunk TD 使用简写 $r_t+\gamma Q$ | 核对 chunk reward 聚合、terminal mask 和 $\gamma^C$ 的代码约定 |
| 式（10）与（11） | noise selection 写 $s_{t+C-d}$，noise critic 回归式写 $s_{t+C}$ | 附录又描述 delayed observation 条件；需要核对实际 noise critic 输入，不能无声地把两式改成一致 |
| §V-C、附录 E.3 | 主文 Dynamic Picking 约 67 ms、$d=3$；附录将 $d=3$ 表为约 100 ms 的离散窗口 | 区分实际推理耗时与控制周期量化的延迟配置。30 Hz 下 3 步是 100 ms，不是 67 ms |
| §IV-A 延迟公式 | $d=\lfloor\ell f\rfloor+1$，其中 $\ell$ 表示推理秒数 | 这是论文采用的量化规则；整数边界也多计一步。不要在示例中混用 floor+1 与 ceil |
| 主文与附录视觉骨干 | 主文概称 ResNet-50，附录具体为 ResNetV2、basic blocks、深度 (3,4,6,3) | 复现按具体结构核对，不按名称直接替换成标准 bottleneck ResNet-50 |

这些是从原文可见的不一致或简化处提出的核查项，**不代表已经查明实现存在 bug**。[^method][^noise][^train]

## 复现难点

### 1. 数据或环境

真机需要 DROID 控制链路、相机同步、可重复的物体运动 / reset、演示以及成功检测器。PDF 没有足够信息让人直接重建所有任务的演示数量、完整数据版本与 detector 阈值；应从官方配置继续补齐，缺失时保留未知。

优先复现 Kinetix 可以减少硬件门槛，但需明确这是 state-based 算法验证，不能冒充真机 VLA 复现。[^sim][^real]

### 2. 训练细节

| 真机参数 | 论文数值 / 说明 |
|---|---|
| Critic / filter / edit / temperature optimizer | Adam，学习率 $3\times10^{-4}$ |
| Base VLA optimizer | AdamW，学习率 $2.5\times10^{-5}$，clip 1.0 |
| Critic batch size | 64 |
| Critic ensemble / 每次抽取数 | 10 / 2，取二者最小值 |
| Target critic Polyak 系数 | $5\times10^{-3}$ |
| 温度初值 / target entropy | 0.01 / $-D/2$，$D=56$ |
| Rollout 候选 | 32 base + 32 edited |
| Backup 候选 | 32 noise → 1 decoded base + 1 edited |
| 单次 update call | 20 critic steps，1 base step，1 edit step，1 temperature step |
| 更新节奏 | 每收集 $K$ transitions 累计一次 update call，在 episode 边界执行；10 episodes 后开始训练 |
| $K$ | Picking 25；Kicking 20；Balancing / Passing 30 |
| 演示混合 | Kicking 每个 critic batch 50%；其余三项 seeded in buffer |

来源：附录 E、表 III–IV。表 III 的 UTD=20 对应 update call 内部 critic 更新次数；由于 call 按 $K$ 累积，**不能直接写成每个环境步都做 20 次梯度更新**。[^train]

还有一个易忽略点：真机 backup 从 live base policy 采样；附录说虽然维护 base-policy Polyak copy，但该 copy 不用于当前 Bellman backup。熵正则仅在 edit objective 中，未加进 critic 的 Bellman target。[^train]

### 3. 评测细节

必须记录真实推理耗时、离散 delay、控制频率、重规划频率，以及 actor/learner 的执行方式。停止条件、30-trial 评估、人工核验和在线交互计时方式也需要复刻。训练时使用某个固定 delay，不应在报告中自动写成可泛化到随机 delay。

### 4. 工程复杂度

核心工程风险是**观测—prefix—候选—执行窗口的索引一致性**。图像 encoder 与小网络的耗时也要算进 end-to-end latency；仿真中把 edit 延迟设为零，只是轻量模块的建模假设。

代码入口可从 `train_offline_rtc.py`、`configs/model/realtime_expo_ft_pi_config.py` 和 README 的实时实验流程开始。官方 README 要求 Real-Time EXPO-FT 对应的 OpenPI、DROID fork 分支；复现应固定实际 checkout 的 commit。本次仅核对 README，没有执行环境安装或代码逐行审计。[^code]

## 是否值得精读

- **标签：值得精读。**
- **判断理由**：本文系统讨论实时 VLA 的推理延迟、动作编辑和 RL 训练时序，并给出真机及仿真对照；附录中的实现细节与实验边界值得结合正文阅读。
- **建议阅读顺序**：Figure 2 与式（4）—（6） → 表 I / II → 式（9）—（11） → 附录 E / F。先理解什么时候读观测、什么时候执行动作，再看网络和超参数。
- **最值得记住的结论**：强行为先验和快速反馈可以分开承担任务；要让 RL 改进在真实系统里兑现，训练中的动作分布和时序必须接近实际部署。

## 证据索引

以下页码均指本地 PDF 的 1-based 物理页码；公式和表号沿用论文。网页用于核验元信息与公开入口，方法及数值以本地 PDF 为依据。

[^metadata]: 论文首页（PDF p.1）；[arXiv v1 元信息](https://arxiv.org/abs/2609.18207v1)。
[^problem]: §I、§III、§IV-A，PDF pp.2–5；[Zotero 跳至 p.4](zotero://open-pdf/library/items/V7RUUSWX?page=4)。
[^method]: Figure 2、§IV-A/B/C、式（4）—（9），PDF pp.4–6；[Zotero 跳至 p.5](zotero://open-pdf/library/items/V7RUUSWX?page=5)。
[^noise]: 式（10）—（11），PDF p.6；附录 A 与 Figure 7，PDF pp.12–13；附录 E.2(e)，PDF p.14；[Zotero 跳至 p.6](zotero://open-pdf/library/items/V7RUUSWX?page=6)。
[^results]: §V-A/C/D、Figure 5–6、Table I，PDF pp.6–9；[Zotero 跳至 p.8](zotero://open-pdf/library/items/V7RUUSWX?page=8)。
[^sim]: §V-B，PDF p.7；附录 B/C、Table II，PDF pp.12–13；[Zotero 跳至 p.13](zotero://open-pdf/library/items/V7RUUSWX?page=13)。
[^real]: §V-C、§VI，PDF pp.7–9；附录 D，PDF pp.12–14；[Zotero 跳至 p.14](zotero://open-pdf/library/items/V7RUUSWX?page=14)。
[^train]: 附录 E/F、Table III–IV，PDF pp.14–17；[Zotero 跳至 p.16](zotero://open-pdf/library/items/V7RUUSWX?page=16)。
[^code]: [作者项目主页](https://pd-perry.github.io/real-time-expo-ft/) 的 Code 链接指向 [pd-perry/expo-ft](https://github.com/pd-perry/expo-ft)；本次于 2026-09-29 核对 README 的标题、Setup、Overview and Code Structure 等部分。README 的可见说明不等于本笔记已验证代码与论文完全一致。
