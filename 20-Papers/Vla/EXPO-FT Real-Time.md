# Learning to Act While Waiting：Real-Time EXPO-FT / RTC 精读笔记

## 输入覆盖范围

- 论文来源：`C:\Users\Administrator\Zotero\storage\YHTV3G2L\Zhu 等 - 2026 - Learning to Act While Waiting RL Finetuning of Generalist Robot Policies Under Inference Latency.pdf`
- 相关代码：`D:\2026_intern\expo-ft`
- 覆盖级别：论文任务设置与方法主线，以及 `expo-ft` 项目的 RTC 离线训练实现。
- 边界说明：论文的 Kinetix 设置是“1M transitions 离线预训练 + 100k environment steps 在线微调”；仓库当前的 DROID/π0.5 示例实现 RTC-SFT，但示例命令不是这组 Kinetix 数字的逐项复现。

## 一句话总结

普通 VLA 在生成新 action chunk 时需要等待，动态环境却不会暂停。RTC 让机器人在等待期间继续执行旧动作，并把已经执行的动作作为新动作生成的 prefix；Real-Time EXPO-FT 再用轻量 edit policy 和 critic 在最新观测下修正、筛选基础 VLA 的候选动作。

## 研究问题

设一次 VLA 推理耗时为 $t$ 秒、控制频率为 $f$ Hz，则机器人等待期间大约经过：

\[
d=\lfloor tf\rfloor+1
\]

个控制步。如果基础策略在 $s_t$ 开始推理，新动作可用时环境可能已经到了 $s_{t+d}$。动态任务（catching、balancing、force-based control）会因此受到明显影响。论文要解决的是：如何保留大 VLA 的先验，同时在推理延迟下维持闭环控制能力，并用少量在线交互进一步优化任务成功率。

## RTC 核心机制

假设 action horizon 为 $H$：

\[
a_{t:t+H-1}=[a_t,a_{t+1},\ldots,a_{t+H-1}]
\]

等待期间若前 $d$ 个动作已经执行或已经承诺执行，则重新规划时固定 prefix、只生成 postfix：

\[
a_{t+d:t+H-1}\sim
\pi_{\mathrm{RTC}}(\cdot\mid s_{t+d},a_{t:t+d-1})
\]

RTC 的核心不是让机器人等模型，而是让机器人继续执行旧 chunk，并在新 chunk 生成时把已确定动作作为条件。

### $d=0,1,2,3,4$ 的含义

这些是同一策略的不同条件模式，不是五个独立模型。

| (d) | 固定 prefix | 重新生成 |
|---:|---|---|
| 0 | 无 | 整个 chunk |
| 1 | (a_0) | (a_1,a_2,\ldots) |
| 2 | (a_0,a_1) | (a_2,a_3,\ldots) |
| 3 | (a_0,a_1,a_2) | (a_3,a_4,\ldots) |
| 4 | (a_0,a_1,a_2,a_3) | (a_4,a_5,\ldots) |

保留 $d=0$ 有三个原因：episode 首次规划没有旧 prefix；保持普通 VLA 的完整 chunk 生成能力；防止模型过度依赖非空 prefix。$d>0$ 则模拟不同长度的推理延迟。

## Offline RTC flow-matching pretraining

论文在 Kinetix 中先用 1M transitions 离线预训练 RTC flow-matching policy，再在线微调。这里的 offline 阶段本质是 prefix-conditioned behavior cloning / flow matching，而不是依赖环境奖励的完整 offline RL。

给定动作 chunk (A=[a_0,\ldots,a_{H-1}]) 和 prefix 长度 (d)，前 (d) 个位置保持 clean，剩余位置加噪：

\[
x_{\tau,j}=\begin{cases}
a_j,&j<d\\
\tau\epsilon_j+(1-\tau)a_j,&j\ge d
\end{cases}
\]

flow-matching loss 只计算 postfix：

\[
\mathcal L=\frac{1}{\sum_jm_j}\sum_jm_j
\left\|v_\theta(x_\tau,s)-(\epsilon-a)\right\|^2,
\quad m_j=\mathbf 1[j\ge d]
\]

离线训练通常随机采样：

\[
d_i\sim U\{0,1,\ldots,d_{\max}\}
\]

这样部署时的 prefix-inpainting 条件会落在训练分布内。

## Online RL 与候选选择

基础 flow-matching VLA 在较早状态 $s_t$ 生成候选：

\[
a^i\sim\pi_{\mathrm{VLA}}(\cdot\mid s_t)
\]

等候选准备好时，环境已到更晚的 (s_{t+d})。轻量 edit policy 使用最新观测对候选作 bounded correction：

\[
\hat a^i\sim\pi_{\mathrm{edit}}(\cdot\mid s_{t+d},a^i),\qquad
\tilde a^i=a^i+\hat a^i
\]

critic 在原始和编辑后的候选中选择：

\[
a^*=\arg\max_{a\in\{a^i,\tilde a^i\}}Q(s_{t+d},a)
\]

因此，基础 VLA 承担主要推理延迟，edit policy 与 critic 负责低延迟地利用最新状态做修正和筛选。原始候选也保留，是因为 edit 不一定总是有益。

## Task Setup：Kinetix

论文在 Kinetix benchmark 的 10 个 dynamic tasks 上实验，环境使用 force-based control、Gaussian action noise，并包含 catching、balancing 等动态运动。

- RTC flow-matching policy：离线 1M transitions 预训练。
- Online finetuning：所有任务 100k environment steps。
- 所有调用基础 flow-matching policy 的方法：每次基础策略调用固定 4-step inference delay。
- 轻量 RLPD policy / edit policy：不增加额外延迟，按 zero additional delay 处理。
- 预训练 BC：额外在 zero delay 下评测，作为无推理延迟的参考。

这里的 $d=4$ 是 4 个环境控制步，不是 4 秒。RTC 语义下，它通常等价于重新规划时保留 4 个已执行 prefix。若从 wall-clock 折算，则近似为 $d=\lfloor tf\rfloor+1$。

zero-delay BC 是理想化 reference，不表示真实系统没有延迟；它回答的是“没有推理延迟时，离线 BC 能达到什么水平”。

## 与 RLPD 的关系

RLPD 是利用离线 demonstrations 与在线数据的 off-policy RL 方法。在该实验语境中，RLPD policy 本身轻量、没有额外推理等待；但若系统调用基础 flow-matching VLA，基础 VLA 的 4-step latency 仍需计入。需要区分“策略自身没有额外延迟”和“整个 VLA 系统 zero delay”。

## `expo-ft` 项目中的对应实现

### 入口与数据转换

入口脚本：

`D:\2026_intern\expo-ft\scripts\dynamic_pick\offline_train.sh`

示例参数：

```bash
--num_data=25
--batch_size=64
--config.p1_use_prefix_conditioning=True
--config.p1_max_delay=10
--max_steps=4000
```

训练入口：`D:\2026_intern\expo-ft\train_offline_rtc.py`。

`process_droid_dataset()` 位于 `D:\2026_intern\expo-ft\expo_ft\env\droid_utils.py`，对每条轨迹执行：

```text
每个 episode 的每个时间步 → 一个 transition
```

长度为 (T) 的 episode 产生 (T) 条 transition，总量为：

\[
N_{\mathrm{transition}}=\sum_kT_k
\]

### Replay buffer 与 action chunk

`D:\2026_intern\expo-ft\expo_ft\data\replay_buffer.py` 的 `insert_dataset()` 将演示标记为 `is_hil=True`、`is_success=True` 并插入 `PiReplayBuffer`。buffer 会把单步动作组织成 action chunk，并随时间推进回填未来动作，因此训练样本接近：

\[
(s_t,a_{t:t+H-1})
\]

### RTCLearner 调用链

`D:\2026_intern\expo-ft\expo_ft\agents\alg\rtc.py` 中，开启 `p1_use_prefix_conditioning` 后调用：

```python
self.actor.train_step_p1_prefix(key, self.actor_train_state,
                                 actor_batch, max_delay)
```

实现位于 `D:\2026_intern\expo-ft\expo_ft\agents\vla\pi05.py`。当 `delay_spec` 为 scalar 时，每个样本采样：

\[
d_i\sim U\{0,1,\ldots,p1\_max\_delay\}
\]

然后只在 postfix 上计算 flow-matching loss。代码注释明确：`d=0` 是 vanilla π0.5 BC，`d=replan_steps` 是 prefix-inpainted deployment regime。

### 不要混淆的数据规模与训练步数

项目示例的：

- `num_data=25`：最多加载 25 个 episode，不是 25 个 transition；
- `len(dataset)`：所有已加载 episode 的时间步总和；
- `max_steps=4000`：4000 次 gradient updates，不是 4000 个 environment steps；
- batch sampling：允许重复使用离线 transitions。

因此，仓库实现了论文所需的 RTC-SFT 机制，但示例命令不能直接声称使用了 1M transitions。若要复现论文的数字，需要准备总时间步约为 1M 的离线轨迹，并按 transition 数量核对，而不能把 `--max_steps=1000000` 当成数据规模。

## 论文与项目对应表

| 论文概念 | `expo-ft` 对应 |
|---|---|
| RTC flow-matching policy | `RTCLearner` |
| offline RTC pretraining | `train_offline_rtc.py` |
| clean action prefix | `train_step_p1_prefix()` 前 (d) 个位置 |
| postfix loss | `postfix_mask` 后的 masked loss |
| random offline delay | scalar `p1_max_delay` 采样 (d) |
| online real-time RL | `RealTimeEXPOFTLearner` 相关流程 |
| 论文 1M transitions | 应由演示轨迹总时间步数实现，脚本不硬编码 |
| 论文 100k environment steps | Kinetix online budget，不等同于 `max_steps` |

## 优势

- 把推理延迟显式转化为 prefix 条件，训练和部署条件更一致。
- 保留大 VLA 的视觉语言先验，只让 edit policy 在附近做局部修正。
- 轻量 edit / critic 可以使用 (s_{t+d}) 做低延迟响应。
- 原始动作与编辑动作同时交给 critic，允许“不修改”。
- offline RTC-SFT 先解决动作分布适配，online RL 再针对最终成功率优化。

## 局限与复现风险

- 固定 $d=4$ 未必覆盖真实硬件的抖动、网络和负载变化。
- prefix 是否与实际执行动作严格对齐，取决于 chunk 调度与观测同步。
- edit policy zero additional delay 不代表基础 VLA zero delay。
- zero-delay BC 是理想参考，不能与 latency-aware policy 无条件等价比较。
- `max_steps`、transition 数、episode 数和 environment steps 是四种不同计量口径。
- 项目 DROID 离线阶段是 demonstration-based actor training，不是 Kinetix 实验的完整 offline RL。

## 对当前研究的启发

1. 将 delay、观测年龄和已执行 prefix 作为策略条件，而不是仅当作工程噪声。
2. 让大模型负责慢但有语义的候选生成，让轻量模块负责高频修正和价值评估。
3. 评测表必须显式报告 $d=0$、$d=4$、online environment steps 与 offline transitions。
4. 训练 delay 分布应覆盖部署分布；固定部署 $d=4$ 时，至少要覆盖 $d=0\ldots4$。
5. 用 critic 在 base / edited candidate 间选择，比强制使用 edit policy 更稳健。

## 是否值得精读

- 标签：**值得精读**
- 理由：论文直接连接 VLA、flow-matching policy、实时控制、推理延迟和在线 RL；RTC prefix-conditioned 训练与 Real-Time EXPO-FT 的 edit / critic 设计也是理解当前项目代码的主线。复现时应进一步核对 Kinetix latency 实现、candidate 数量、critic target 与 100k online-step 预算。

## 关键术语速查

| 术语 | 含义 |
|---|---|
| $t$ | 一次基础 VLA 推理耗时 |
| $f$ | 环境控制频率 |
| $d$ | 离散 inference delay / 已固定 prefix 长度 |
| $H$ | action horizon |
| prefix | 已执行或已承诺的动作前缀 |
| postfix | 在最新状态下重新生成的动作后缀 |
| RTC-SFT | 带 action-prefix conditioning 的离线 flow-matching / BC |
| edit policy | 在 base action 附近生成局部修正的轻量策略 |
| critic | 评估候选动作长期价值的 Q function |
| zero delay | 理想化 $d=0$ 评测条件 |
