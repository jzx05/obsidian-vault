# Reinforcement Learning for Real-Time Vision-Language-Action Policies

## 输入覆盖范围

- **作者**：Perry Dong、Kuo-Han Hung、Dorsa Sadigh、Chelsea Finn；Stanford University。
- **方法**：Real-Time EXPO-FT。
- **版本**：arXiv:2609.18207v1，2026-09-16。笔记核对日期：2026-09-29。
- **来源**：本地 17 页 PDF；已核对正文 III–V、公式（1）–（11）、附录 A–F、表 I–IV，并查看关键公式和结果表的页面图像。
- **本地 PDF**：C:\Users\Administrator\Zotero\storage\V7RUUSWX\Dong 等 - 2026 - Reinforcement Learning for Real-Time Vision-Language-Action Policies.pdf
- **关联笔记**：[[EXPO-FT]]。
- **表述约定**：“原式”对应论文；“展开式 / 解读”是为理解而补充的表达。论文内部表述不一致之处单独标注。

## 1. 论文的核心点

**慢 VLA 负责提出动作候选，快 edit policy 根据执行前的最新观测修正动作，action critic 选出高价值候选；训练和 Bellman backup 显式考虑两个时刻之间的延迟。**〔Abstract、§I、§IV〕

论文把问题分为两个层面：

1. **动作连续性**：VLA 推理时机器人仍在运动，新动作必须接上正在执行的动作。RTC 通过已承诺动作 prefix 的条件化处理这个问题。
2. **反应及时性与可靠性**：RTC 的新 chunk 仍由旧观测生成，无法响应等待期间的随机变化。执行前用新观测编辑、评分，并通过在线 RL 优化最终成功率，是本文的关键增量。

| 模块                                     | 信息条件                 | 职责                   |
| -------------------------------------- | -------------------- | -------------------- |
| Base VLA(RTC compilable) / flow policy | 较早观测、已承诺 prefix、采样噪声 | 异步生成多个候选             |
| Edit policy                            | 最新观测、候选的可执行窗口        | 快速生成有界修正             |
| Action critic                          | 最新观测、原始或编辑后的动作窗口     | 动作选择与 chunk-level TD |
| Noise critic                           | 噪声及相应状态条件            | Backup 时预筛噪声，减少完整解码  |

主要实验结论：

- Kinetix 10 项任务，基础策略有 4 步延迟时，平均成功率 **96.2%**。
- 四项真机动态任务，每任务在线交互数据最多 10 分钟，平均从 SFT 的 **12.5/30** 提高到 **29/30**。
- Noise filtering 在相同 training compute 下提升学习效率，作用于训练 backup；rollout 仍保留完整候选集。

“无人工干预”指在线 rollout 不用人类接管动作；演示和部分人工 reset 仍存在。10 分钟是在线机器人数据预算，不是整个训练流程的墙钟时间。

## 2. 符号与正确时间轴

### 2.1 符号

| 符号 | 含义 |
|---|---|
| $t$ | 环境控制步下标 |
| $\ell$ | 一次 VLA 推理耗时（秒），用于避免与 $t$ 混淆 |
| $f$ | 控制频率，Hz |
| $d$ | 推理延迟对应的控制步数 |
| $H$ | 完整预测 chunk 长度 |
| $C$ | 每次执行的动作窗口长度 / 重规划间隔 |
| $a_{u:v}$ | 半开区间 $(a_u,\ldots,a_{v-1})$，长度 $v-u$ |
| $p_t=a^{\mathrm{prev}}_{t:t+d}$ | 推理期间将执行的已承诺 prefix |
| $\epsilon^i$ | 第 $i$ 个候选的采样噪声 |
| $N$ | 基础候选数量 |
| $\hat a,\tilde a$ | 编辑增量、编辑后动作 |
| $Q_\phi,Q_{\phi'}$ | 在线 action critic、target action critic |
| $Q_\psi^{\mathrm{dn}}$ / $Q_f$ | Noise filter critic，正文 / 附录记号 |
| $\alpha,\beta$ | 熵温度、编辑幅度界限 |
| $D=C\times7$ | 真机 edit 输出维数，$C=8$ 时为 56 |

论文给出：

$$
d=\lfloor \ell f\rfloor+1.
$$

$\ell f$ 是推理期间跨过的控制周期数。按此写法，恰好整数时仍多计一步；例如 $0.2\times20=4$，代入该公式是 5，不能又写成 4。仿真可直接规定 $d=4$，无需先测 GPU 墙钟时间。

一般问题设定假设 $1\le d\le C$。按实际截取 $[d,d+C)$，还需 $d+C\le H$。

### 2.2 时间轴

~~~text
时刻 t                          时刻 t+d                    时刻 t+d+C
读 s_t，启动 VLA               读新观测 s_{t+d}             当前窗口结束
输入已承诺 prefix              edit + action Q 选择         切换下一窗口
|------- VLA 慢推理 ------------|
|------- 执行旧 prefix ---------|-------- 执行选中的 C 步 --------|
~~~

下一轮 VLA 推理也提前启动，使候选在切换时准备好。

- 基础 VLA 看的是 $s_t$，并未看到未来的 $s_{t+d}$。
- Edit 和 action Q 在候选准备好后运行，可以读取那时的最新观测。
- Prefix 在 $t$ 时已确定，但不一定已执行完；它在随后 $d$ 步逐步执行。
- “零额外延迟”是对轻量模块的建模近似，不表示物理计算耗时严格为零。
- Edit 在重规划边界生成整个 $C$ 步修正窗口，不能理解成每个 30 Hz 控制步都重新编辑。

此前将 RTC 基础条件写成 $(s_{t+d},p_t)$ 是错误的；基础条件应为 $(s_t,p_t)$。

## 3. EXPO / EXPO-FT 背景公式（1）–（3）

来源：§III，PDF pp.3–4。

### 3.1 Edit policy：式（1）

$$
\mathcal L(\pi_{\mathrm{edit}})
=
-\mathbb E_{\substack{(s_t,a_t)\sim\mathcal D\\
\hat a_t\sim\pi_{\mathrm{edit}}}}
\left[
Q_\phi(s_t,a_t+\hat a_t)
-\alpha\log\pi_{\mathrm{edit}}(\hat a_t\mid s_t,a_t)
\right].
\tag{1}
$$

$$
\hat a_t\in[-\beta,\beta],\qquad
\tilde a_t=a_t+\hat a_t.
$$

最小化损失使编辑后的动作获得更高 Q，同时保持一定熵。Q 梯度作用于小 edit 网络，无需经过 VLA 的完整生成过程反传。$\beta$ 限定偏离基础先验的幅度。

### 3.2 On-the-fly 策略：式（2）

$$
\tilde a^*
=
\arg\max_{a\in\bigcup_{i=1}^{N}\{a^i,\tilde a^i\}}
Q_\phi(s,a).
\tag{2}
$$

OTF 是“采样—编辑—评分—选择”组成的决策过程，不是另一个网络。保留原始候选让 critic 可以选择不编辑，避免强制执行错误修正。

### 3.3 TD critic：式（3）

$$
\mathcal L(\phi)
=
\mathbb E_{(s_t,a_t,s_{t+1})\sim\mathcal D}
\left[
\left(
r_t+\gamma Q_{\phi'}(s_{t+1},\tilde a^*_{t+1})
-Q_\phi(s_t,a_t)
\right)^2
\right].
\tag{3}
$$

用实际 reward 与下一状态的 target Q 自举监督当前 Q。本文继承这套结构，再把动作和下一状态改为显式考虑延迟的 chunk 形式。

## 4. 实时执行公式（4）–（6）

来源：§IV-B、Figure 2，PDF pp.4–5。

### 4.1 异步基础候选：式（4）

$$
a^i_{t:t+H}
=
\pi_{\mathrm{VLA}}
\left(s_t,a^{\mathrm{prev}}_{t:t+d},\epsilon^i\right),
\qquad \epsilon^i\sim p(\epsilon).
\tag{4}
$$

输入为较早观测、已承诺 prefix 和随机噪声。前 $d$ 个位置与等待期间的实际动作对齐，作为 clean prefix inpaint。

当候选准备好，前 $d$ 个时间位置已经过去，真正要执行的是：

$$
b^i=a^i_{t+d:t+d+C}.
$$

因此 edit 的对象是后续 $C$ 步窗口，而非完整 $H$ 步或已经执行完的 prefix。

### 4.2 新观测下编辑：式（5）

$$
\hat a^i_{t+d:t+d+C}
\sim
\pi_{\mathrm{edit}}^\theta
\left(
\cdot\mid s_{t+d},a^i_{t+d:t+d+C}
\right).
\tag{5}
$$

$$
\tilde a^i_{t+d:t+d+C}
=
a^i_{t+d:t+d+C}+\hat a^i_{t+d:t+d+C}.
$$

机器人等待期间状态变化，甚至发生随机扰动；edit 在执行前读取新的图像和 proprioception，才有机会做出针对性修正。

### 4.3 新观测下选择：式（6）

$$
\tilde a^*_{t+d:t+d+C}
=
\arg\max_{
a\in\bigcup_{i=1}^{N}
\{a^i_{t+d:t+d+C},\tilde a^i_{t+d:t+d+C}\}
}
Q_\phi(s_{t+d},a).
\tag{6}
$$

评分也需对齐执行时刻。附录 E 明确：实际选择使用 target ensemble 随机抽两个 Q 后的 minimum，再做确定性 argmax，没有候选 softmax。

### 4.4 为什么 RTC+RL 仍不等于本文？

RTC 提供 prefix-conditioned 连续动作生成，但基础候选仍依赖旧观测。本文增加了在执行前使用最新信息的 edit/selection，并让训练和 backup 与这个过程一致。

所以需要区分“动作接得上”与“能响应等待期间的新变化”，两者分别由 RTC 和实时编辑机制着重处理。

## 5. 训练目标（7）–（11）

### 5.1 Base VLA 的 prefix-conditioned flow matching：式（7）

论文原式：

$$
A_t^\tau=\tau A_t+(1-\tau)\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),
$$

$$
\mathcal L_{\mathrm{BC}}(\pi_{\mathrm{VLA}})
=
\mathbb E_{(s_t,A_t)\sim\mathcal D}
\left[
\left\|
m_d\odot
\left(
v_{\mathrm{VLA}}(A_t^\tau,s_t,\tau_d)
-(\epsilon-A_t)
\right)
\right\|_2^2
\right].
\tag{7}
$$

$m_d$ 将前 $d$ 个位置的损失置零；论文规定 prefix flow time 为 1，即 clean actions。将文字条件展开：

$$
m_{d,j}=\mathbf1[j\ge d],\qquad
\tau_{d,j}=
\begin{cases}
1,&j<d,\\
\tau,&j\ge d,
\end{cases}
$$

$$
A_{t,j}^{\tau_d}
=
\tau_{d,j}A_{t,j}+(1-\tau_{d,j})\epsilon_j.
$$

Prefix 不计算速度损失，但 postfix 的预测可以利用 prefix 信息。

**为什么有 $d=0$？** 附录 E.1 明确说用来覆盖 episode 开头的 boot regime，此时没有已承诺 prefix，整个 chunk 参与训练；$d>0$ 覆盖 delayed inpainting。

**公式方向疑点**：对上述 $A^\tau$ 求导得到 $A-\epsilon$，原式 target 却写成 $\epsilon-A$。它需要结合向量场与反向积分约定核对；仅凭这一公式不能确定是方向约定还是笔误。笔记保留原式，不擅自替作者修正。

本地项目此前核对到 $x_\tau=\tau\epsilon+(1-\tau)A$、target $\epsilon-A$、prefix time 为 0。该实现使用另一时间方向，复现须同时检查插值、target 和 Euler 积分符号。

### 5.2 Chunk edit loss：式（8）

$$
\mathcal L(\pi_{\mathrm{edit}})
=
-\mathbb E_{\substack{(s_t,a_{t:t+C})\sim\mathcal D\\
\hat a_{t:t+C}\sim\pi_{\mathrm{edit}}}}
\left[
Q_\phi(s_t,a_{t:t+C}+\hat a_{t:t+C})
-\alpha\log\pi_{\mathrm{edit}}
(\hat a_{t:t+C}\mid s_t,a_{t:t+C})
\right].
\tag{8}
$$

这里 $t$ 已是执行窗口起点，可理解为把式（5）的 $t+d$ 重新记成 $t$。不能据此认为 edit 又回到了 VLA 的旧观测。

真机 edit 用 $D=C\times7$ 维 tanh-Gaussian，乘任务 edit scale 后加到 base chunk。Base VLA 仍通过式（7）更新；并非所有模块都直接最大化 Q。

### 5.3 Chunk critic：式（9）

论文原式：

$$
\mathcal L(Q_\phi)
=
\mathbb E_{(s_t,a_{t:t+C},s_{t+C})\sim\mathcal D}
\left[
\left(
r_t+\gamma Q_{\phi'}(s_{t+C},\tilde a^*_{t+C:t+2C})
-Q_\phi(s_t,a_{t:t+C})
\right)^2
\right].
\tag{9}
$$

一个 transition 跨越 $C$ 步，因此 reward 和折扣的计量单位必须一致。若 $\gamma$ 表示底层单步折扣，下式是便于理解的**展开式**：

$$
R_t^{(C)}=\sum_{j=0}^{C-1}\gamma^j r_{t+j},
$$

$$
y_t=R_t^{(C)}
+\gamma^C m_t
Q_{\phi'}(s_{t+C},\tilde a^*_{t+C:t+2C}),
$$

$m_t$ 控制是否 bootstrap，窗口内 terminal 需按实际结束位置处理。附录 F 明确区分 RLPD 单步 $\gamma$ 与 chunk 方法 $\gamma^C$，所以不能仅凭正文简式来决定实现折扣。

附录 E 说明 **entropy 不进入 Bellman backup**，只影响 edit objective。Kick 和 Balance 还训练包含 terminal 的 reward windows，其 target 只有观察到的 reward。

### 5.4 Noise critic 的作用

每个 TD target 若完整解码 32 个 VLA 候选，成本很高。Noise critic 预测“某个 seed 最终会产生多高价值的动作”，先低成本过滤，再让 action Q 做最后选择。

~~~text
Bellman backup：
32 个 Gaussian seeds
→ noise Q 打分，保留 1 个
→ VLA 完整解码 1 次
→ 生成 1 个 edit
→ 比较 base / edited 共 2 个候选
→ 构造 TD target
~~~

它不是实际执行机器人动作的 actor，也不等同于 DSRL 用 SAC 学 noise policy。

### 5.5 两级筛选：式（10）

$$
\epsilon^*
=
\arg\max_{i\in[N]}
Q_\psi^{\mathrm{dn}}(s_{t+C-d},\epsilon_i),
$$

$$
a=
\left[
\pi_{\mathrm{VLA}}
\left(
s_{t+C-d},
a^{\mathrm{prev}}_{t+C-d:t+C},
\epsilon^*
\right)
\right]_{d:d+C},
$$

$$
\tilde a^*_{t+C:t+2C}
=
\arg\max_{a'\in\{a,a+\hat a\}}
Q_{\phi'}(s_{t+C},a'),
\quad
\hat a\sim\pi_{\mathrm{edit}}(\cdot\mid s_{t+C},a).
\tag{10}
$$

Backup 也复现时序：用 $s_{t+C-d}$ 生成未来候选，在 $s_{t+C}$ 编辑、评分。若直接用 $s_{t+C}$ 生成慢 VLA 动作，就会让训练目标使用执行时没有的信息条件。

### 5.6 Noise Q 回归：式（11）

论文原式：

$$
\mathcal L(Q_\psi^{\mathrm{dn}})
=
\mathbb E
\left[
\left(
Q_\psi^{\mathrm{dn}}(s_{t+C},\epsilon^*)
-
\operatorname{sg}
\left[
Q_{\phi'}(s_{t+C},\tilde a^*_{t+C:t+2C})
\right]
\right)^2
\right].
\tag{11}
$$

$\operatorname{sg}$ 是 stop-gradient；noise Q 通过 MSE 学 action Q 的评分。附录 E 说明这种监督回归不需要独立的 target filter network。

**状态下标需核对**：式（10）使用 $s_{t+C-d}$，式（11）写 $s_{t+C}$；附录 E 又明确 filter 额外接收基础策略所用 delayed observation。实现不能简化为“始终只有单一状态”，须核对 fresh/delayed 输入。

**回归 target 需核对**：式（11）写最终选择的 chunk；附录描述为 denoised survivor 的外层 target Q。回归 base-only 还是 base/edit 最大值，应进一步对照代码，不把两种表述强行当成完全相同。

### 5.7 Rollout 与 backup 候选数

| 场景 | Raw seeds | 完整解码候选 | Edit 候选 | Action Q 最终比较 |
|---|---:|---:|---:|---:|
| 真机 rollout | 32 | 32 | 32 | 64 |
| Noise-filtered backup | 32 | 1 | 1 | 2 |

Noise filtering 的证据是同计算量下训练更有效率，不能据此宣称 rollout 加速 32 倍。真实成本还包括共享 VLM 编码、小网络计算和批处理。

## 6. 训练流程与数据分工

来源：§IV-C、附录 C/E。

1. 收集任务 demonstrations，建立 success detector 与 normalization stats。
2. 对 base VLA 做 RTC-SFT；正文建议初始化达到约 30% 或更高成功率。
3. 演示初始化 replay，开始无在线人类接管的 rollout。
4. 按式（4）–（6）实时执行，存储实际动作与环境反馈。
5. 更新 action critic、noise filter、edit、温度，以及 base VLA 的 BC。
6. 使用与训练相同的 latency condition 评估最终 checkpoint，除非特别指定。

| 场景 | Prefix 长度 | Base BC 数据 |
|---|---|---|
| 真机 offline RTC-SFT | 每样本 $U\{0,\ldots,d_{\max}\}$ | 任务 demonstrations |
| 真机 online | 首 chunk 为 0，之后为部署 delay | demos + successful online episodes |
| Kinetix online | 每样本重采样 $U\{0,\ldots,4\}$ | 所有 demos / rollouts，不限成功 |

所以“在线 $d$ 固定”是本文真机配置，不适用于仿真。

## 7. 主实验结果与消融

### 7.1 Kinetix 完整结果：Table II

来源：§V-B、附录 B/C，PDF pp.7、12–13。

- Symbolic/vector-state Kinetix，**未使用真正的视觉语言模型**，base 为 state-based flow policy。
- 正文报告 offline 1M transitions。
- 每 run online **100k environment steps**，4 seeds；不是十项任务合计 100k。
- RL 结果汇总 4 seeds × 100 evaluation episodes。
- BC 与 RTC 固定策略参考按表注各 512 episodes。
- Delay-4 方法每 4 步 replan，$d=4,C=4$；RLPD 为零 delay。

单位：成功率 %。

| 任务 | BC d=0 | RLPD d=0 | BC d=4 | RTC d=4 | DSRL d=4 | DSRL+RTC | EXPO-FT d=4 | EXPO-FT+RTC | Real-Time EXPO-FT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Car Launch | 94 | 97 | 51 | 70 | 76 | 79 | 44 | 64 | 98 |
| Cartpole Thrust | 100 | 57 | 37 | 92 | 49 | 85 | 99 | 96 | 98 |
| Catapult | 62 | 83 | 31 | 42 | 36 | 49 | 18 | 47 | 93 |
| Catcher | 97 | 90 | 23 | 90 | 40 | 71 | 90 | 85 | 97 |
| Unicycle | 97 | 90 | 58 | 74 | 48 | 86 | 48 | 87 | 99 |
| Hard Lunar Lander | 95 | 70 | 57 | 87 | 75 | 79 | 95 | 90 | 94 |
| Half-Cheetah | 88 | 93 | 72 | 75 | 86 | 85 | 75 | 79 | 98 |
| Trampoline | 84 | 47 | 68 | 85 | 43 | 42 | 93 | 83 | 94 |
| Chain Lander | 95 | 90 | 94 | 94 | 92 | 96 | 90 | 94 | 92 |
| Grasp | 95 | 97 | 61 | 91 | 72 | 89 | 97 | 92 | 99 |
| **论文平均** | **90.7** | **81.4** | **55.2** | **80.0** | **61.7** | **76.1** | **74.9** | **81.7** | **96.2** |

平均按原表保留；逐项数值已取整，直接平均显示数可能与原文差 0.1 个百分点。

本文较 DSRL、DSRL+RTC、EXPO-FT、EXPO-FT+RTC 分别提高 34.5、20.1、21.3、14.5 个百分点；比零 delay RLPD 高 14.8 个百分点。

**“10/10 最佳”的判据**：Table II 对达到该任务最佳 RL 结果 $0.95$ 倍的所有方法标粗。本文十项均满足此判据，但不是逐项严格第一，例如 Chain Lander 为 92%，DSRL+RTC 为 96%；Cartpole 本文 98%，EXPO-FT 99%。

零延迟 BC 是固定 pretrained policy 的参考，不是在线 RL 不可超越的性能上界。

### 7.2 真机完整结果：Table I

来源：§V-C、Table I、Figure 5，PDF pp.7–8。

每任务 30 trials；训练在最多 10 分钟在线数据或某策略达到 30/30 的任务比较协议下停止。评估成功由人类观察者独立确认。

| 任务 | SFT | SFT+RTC | RLPD | DSRL | DSRL+RTC | EXPO-FT | EXPO-FT+RTC | Real-Time EXPO-FT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dynamic Picking | 19/30 | 22/30 | 0/30 | 23/30 | 25/30 | 21/30 | 24/30 | **30/30** |
| Ball Balancing | 8/30 | 12/30 | 12/30 | 11/30 | 15/30 | 18/30 | 23/30 | **28/30** |
| Object Passing | 10/30 | 22/30 | 0/30 | 23/30 | 23/30 | 19/30 | 27/30 | **30/30** |
| Soccer Kicking | 13/30 | 16/30 | 6/30 | 16/30 | 17/30 | 17/30 | 26/30 | **28/30** |
| **论文平均** | **12.5/30** | **18/30** | **4.5/30** | **18.3/30** | **20/30** | **18.8/30** | **25/30** | **29/30** |

Balance 和 Kick 达到 10 分钟上限时为 28/30；不能把约 97% 写成四项全为 100%。

### 7.3 Delay 与速度：Figure 6

- H17 Unicycle 比较 $d=0,1,2,3,4$，正文说明在不同 delay 下训练；不能当作单一固定模型免训练泛化到所有 delay。
- RTC 随延迟增加变差，本文曲线较稳定。
- Object Passing 测 $0.5\times,0.75\times,1.0\times,1.25\times$ 速度。本文接近 100%，非实时版本随速度提高下降。
- 图中没有提供每点精确数值表，因此不从曲线杜撰小数。

### 7.4 Noise filtering：附录 A、Figure 7

Car Launch、Catcher V3、Half-Cheetah、Grasp Easy 比较“先 noise Q 过滤”和“完整解码后仅 action Q 过滤”。横轴是 training compute（PFLOPs）。结果支持同算力预算下的学习效率收益，而非精确的墙钟加速倍数。

## 8. 附录 C：仿真设置与训练细节

### 8.1 环境和基础策略

| 项目 | 设定 |
|---|---|
| Benchmark | Kinetix symbolic/vector-state |
| 任务 | car_launch、cartpole_thrust、catapult、catcher_v3、h17_unicycle、hard_lunar_lander、mjc_half_cheetah、trampoline、chain_lander、grasp_easy |
| Action noise | Gaussian，标准差 0.1 |
| 成功判断 | 环境 episode-solved flag |
| Seeds / budget | 4 seeds；每 run 100k env steps |
| Base checkpoint | RTC benchmark 公开的 per-level BC flow policy |
| Channel dimension | 256 |
| Channel hidden dimension | 512 |
| Token hidden dimension | 64 |
| 层数 | 4 |
| Horizon | $H=8$ |
| 文中基础训练 flow steps | 5 |
| Rollout / backup | 10 Euler denoising steps |
| 基础 checkpoint 属性 | 附录称其不是 delay-conditioned |
| Delay / execution | $d=4,C=4$；固定 $[0:4)$，执行 $[4:8)$ |

正文用“RTC flow policy offline pretraining”概括流程，附录区分了公开 BC 初始化与后续 prefix-conditioned 训练。不能据标题就认为公开 checkpoint 原本已具备完全相同的 delay conditioning。

### 8.2 在线更新配置

| 参数 | 值 |
|---|---|
| Base optimizer | AdamW |
| Base LR | $3\times10^{-4}$ |
| Weight decay | $10^{-2}$ |
| Gradient norm clip | 10 |
| Warmup | 1000 steps |
| Prefix | 每样本独立重采样 $d\sim U\{0,\ldots,4\}$ |
| Base BC 数据 | 全部 rollout + demos，不限成功 |
| Q ensemble / subsample | 10 / 2 |
| Hidden layers | (256,256,256)，LayerNorm |
| State encoder | MLP，256 维输出 |

训练样本的随机 prefix 与环境执行时固定 delay 是不同配置；主实验并非每步随机改变环境 delay。

## 9. 附录 D：真机任务、观测与检测器

### 9.1 统一设定

- 单臂 DROID 控制 setup，30 Hz。
- 末端 Cartesian velocity + gripper velocity，实际动作 7 维。
- 常规输入：exterior + wrist RGB，各 $224\times224$，加 proprioception。
- 成功 detector 触发时 reward=1 并终止；timeout reward=0，计失败。
- 有 task-specific episode horizon，但此版本附录未列齐四项 horizon 数值。
- Reset 根据任务自动完成或由人类操作。

### 9.2 任务目标与成功判据

| 任务 | 目标 | 附录明确给出的 detector 细节 |
|---|---|---|
| Dynamic Picking | 抓取转盘上的移动方块 | 末端高度超过 0.30、夹爪闭合超过中间开度阈值，连续 5 步 |
| Ball Balancing | 转动黑盘，使乒乓球保持中心附近 | 球位于指定中心容差内连续 10 帧 |
| Object Passing | 接住另一机械臂随机运动传来的物体 | wrist-view 检测到物体且夹爪闭合，连续 5 步 |
| Soccer Kicking | 将球踢入小球门并避开运动守门员 | wrist-view-based detector；未给完整几何阈值 |

Detector 使用机器人自身 observation stream，不需额外外部仪器。中心容差、夹爪精确阈值、随机化数值边界等未报告部分不自行补全。

### 9.3 Critic / edit 的附加状态

- Balance：盘中心、球位置、球速度。
- Kick：守门员位置和速度。
- 放入 proprioception 未用槽位，提供给 critic、noise filter、edit policy；不改变 base VLA 自身 state 输入，保持 SFT checkpoint 与 normalization 兼容。
- Balance 从 critic 输入移除垂直 $z$，因为它随 episode 时间单调漂移，可能让 Q 利用时间捷径。
- DSRL、RLPD 的 critics 获得相同 privileged state dimensions。

因此复现不能只准备通用 RGB/proprioception，还需这些检测器派生状态，并对齐 baseline 信息条件。

### 9.4 相机与历史帧

- 三项任务：exterior+wrist 通道堆叠，critic 输入 6 channels。
- Balance：exterior 在 $t,t-k,t-2k$ 的三帧，policy 不输入 wrist；critic 为 9 channels，VLA 使用相应三图配置。
- 该段未列出 frame interval $k$ 的具体值，不能直接写成连续三帧。
- Policy 不输入 wrist 不等于 detector 不能读取机器人流中的 wrist。
- Figure 9 给出完整执行序列；Figure 10 橙框给出初始化随机区域，但未列全部坐标范围。

## 10. 附录 E：真机模型、优化、调度和延迟

### 10.1 Base VLA 初始化

| 项目 | 值 |
|---|---|
| Base VLA | $\pi_{0.5}$ |
| Language backbone | gemma_2b_lora |
| Action expert | gemma_300m_lora |
| Padded action dimension | 32 |
| Output action dimension | 7 |
| Horizon | $H=16$ |
| State | Cartesian proprioception |
| Image size | $224\times224$ |
| 初始化 | 每任务 prefix-conditioned RTC LoRA SFT |
| Offline prefix | $d\sim U\{0,\ldots,d_{\max}\}$ |
| Offline image encoder | 可训练 |

附录未列齐每任务演示条数、SFT updates、$d_{\max}$。本地脚本中的 25 demos / 4000 updates 只能标为项目示例，不能替代论文参数。

### 10.2 Action critic

- REDQ-style 10-network ensemble，LayerNorm，hidden (256,256,256)。
- 包括 rollout selection 和 Bellman target 的 **每次 Q evaluation**，均从 target ensemble 随机抽两个 Q，取 minimum。
- Target 用 Polyak averaging：

$$
\phi'\leftarrow(1-\tau_Q)\phi'+\tau_Q\phi,
\qquad\tau_Q=5\times10^{-3}.
$$

- Kick、Balance 包含 terminal reward windows 的附加训练，target 仅含观察 reward。

### 10.3 Critic 视觉 encoder

- Pre-activation ResNetV2，**basic/non-bottleneck** residual blocks。
- Stage depths=(3,4,6,3)。
- GroupNorm，4 groups。
- Base filters=64，逐 stage 翻倍至 512。
- Stem 为 stride-2 $7\times7$ convolution，再 max-pooling。
- 多视图按 channel 堆叠输入同一个 encoder，常规 6 channels，Balance 9 channels。
- Dense+LayerNorm 输出 512 维 image embedding。
- Proprioception 嵌入 64 维；与 image embedding、展平 action chunk 拼接后预测 Q。

正文概称“ResNet-50”，附录却明确是 non-bottleneck blocks；复现应按上述结构，而不是直接换成标准 bottleneck ResNet-50。

### 10.4 Edit 与 rollout action selection

- Tanh-squashed Gaussian，$D=C\times7=56$。
- 输入 critic image embedding、proprio embedding、base action chunk；复用 critic image encoder。
- Hidden=(256,256,256)。
- 输出约束在 $[-1,1]^D$，乘 task-specific edit scale 后加到动作上。
- Dynamic Pick 对旋转 edit 分量做零 mask，仅修改 translation 和 gripper。
- Rollout：32 stochastic base chunks，各 10 Euler steps；每个生成 1 个 edit，共 64 个候选。
- 多噪声候选共享 VLM prefix 编码，仅计算一次这一部分。
- 使用 target-Q two-subsample minimum 的确定性 argmax，不对候选 softmax。

### 10.5 Noise-Q backup filter

- 32 Gaussian seeds，单个形状为 $H\times32$。
- Argmax 保留 1 个，sampling temperature=0。
- 完整解码 1 个，采样 1 个 edit；outer Q 比较 2 个候选。
- Filter 是 2-network ensemble，每个 critic step 更新。
- MSE 回归 outer target-Q，target stop-gradient。
- 无独立 target filter network。
- 额外接收 base VLA 所用 delayed observation 的 image embedding 与 proprioception。
- Rollout 不使用这个过滤缩减机制。

### 10.6 Base VLA 在线训练

- 对 demos + successful online episodes 做 prefix-conditioned BC。
- 每 update call 恰好 1 次 base-policy step。
- 第一 chunk transitions 用 $d=0$；随后用部署 delay，不随机重采样。
- 可训练 language LoRA adapters，以及 frozen non-LoRA language weights 之外的参数，**包括 SigLIP vision tower 和 projection layers**。
- Frozen language weights 为 bfloat16。
- AdamW：$\beta_1=0.9,\beta_2=0.95,\epsilon=10^{-8}$，weight decay $10^{-10}$。
- 恒定 LR $2.5\times10^{-5}$，gradient norm clip=1.0，no EMA。
- 维护 $\tau_\pi=10^{-3}$ 的 base-policy Polyak copy，但当前 Bellman backup 使用 **live base policy**，不使用该副本。

不能把原 EXPO-FT 的“在线冻结视觉 encoder”直接套过来，本篇附录的 trainable set 包含 SigLIP。

### 10.7 Table III：共享超参数

| 超参数 | 值 |
|---|---|
| Critic/filter/edit/temperature optimizer | Adam，$3\times10^{-4}$ |
| Base optimizer | AdamW，$2.5\times10^{-5}$，clip 1.0 |
| Critic target $\tau_Q$ | $5\times10^{-3}$ |
| Base Polyak $\tau_\pi$ | $10^{-3}$ |
| 初始 $\alpha_0$ | 0.01 |
| Target entropy | $-D/2=-28$，$D=56$ |
| Critic minibatch | 64 |
| UTD | 20 |
| Q ensemble / subsample | 10 / 2 |
| Filter ensemble | 2 |
| $H$ | 16 |
| Rollout base / edit candidates | 32 / 32 |
| Backup seeds / survivors / edits | 32 / 1 / 1 |
| Denoising steps | 10 |
| Image / state embedding | 512 / 64 |
| Hidden layers | (256,256,256) |

Entropy 仅进入 edit objective，不进入 Bellman backup。Table III 未明确列出主方法各任务 $\gamma$，不可把附录 F 的 baseline 参数直接当作已经确认的主方法参数。

### 10.8 Table IV：任务特定参数

这里 $K$ 是每收集多少 transitions 积累一次 update call，不是式（10）附近文字泛指的 edit 候选数。

| 任务 | Edit scale | Replan $C$ | Delay $d$ | $K$ | Prior data | Env steps |
|---|---:|---:|---:|---:|---|---:|
| Dynamic Picking | 0.1 | 8 | 3 | 25 | Seeded in buffer | 约 18k |
| Soccer Kicking | 0.05 | 8 | 5 | 20 | 每 batch 固定 50% demos | 约 18k |
| Ball Balancing | 0.1 | 8 | 5 | 30 | Seeded in buffer | 约 18k |
| Object Passing | 0.1 | 8 | 5 | 30 | Seeded in buffer | 约 5k |

Seeded 表示先把 demos 插入 online replay，后续占比随在线数据变化；不等于固定 50%。

### 10.9 每次 update call 到底做什么？

1. 取 $64\times20=1280$ transitions。
2. 分成互不重叠的 minibatches，20 次 critic updates，filter 随 critic 更新。
3. 1 次 base-policy update。
4. 1 次 edit-policy update。
5. 1 次 temperature update。

Base:critic 梯度步数比是 **1:20**。每收集 $K$ 个 transitions 积累一次 update call，在 episode 边界执行。完成前 10 个 episodes 后才开始训练。

### 10.10 图像增强

Current 与 next observations 独立增强；每视图：

- 95% random crop，然后 resize 至 $224\times224$。
- 随机旋转 $[-5^\circ,5^\circ]$。
- Brightness/contrast/saturation 各 $\pm0.1$ color jitter。

同一增强程序用于 critic、filter、edit 和 base-policy inputs。

### 10.11 Wall-clock 与 chunk-delay 两种协议

**Wall-clock**：软件设置 $d=0$，但真实 inference 有耗时。Kick/Balance/Passing 每次动作采样额外 sleep 100 ms；Pick 不额外注入 sleep。

**Chunk-delay**：用 $d$ 步旧观测，将 in-flight actions 固定于 $[0,d)$，执行新动作 $[d,d+C)$。Pick 为 $d=3$，其余为 $d=5$。

正文报告：

- 服务器 base inference 约 67 ms。
- 后三项额外 100 ms，总约 167 ms，取 $d=5$。
- Pick 保留原本约 67 ms，取 $d=3$；30 Hz 下的离散 3-step window 约 100 ms。

因此“实际测得 67 ms”和“3 步覆盖 100 ms”是不同计量口径。$d=0$ 也有不同含义：仿真参考可表示理想无延迟；wall-clock baseline 的软件 $d=0$ 表示未启用显式 chunk-delay，不表示真实计算即时完成。

## 11. 附录 F：Baseline 实现

### 11.1 RLPD

**不使用 VLA actor**。从头训练单步 7D tanh-Gaussian policy，每控制步调用，零 inference delay。此前“RLPD 还受 base VLA 的 4 步延迟影响”的解释不符合本文。

| 参数 | 真机 RLPD |
|---|---|
| Actor | 单步 7D tanh-Gaussian |
| Hidden | (256,256,256) |
| Optimizer / LR | Adam，$3\times10^{-4}$ |
| Discount | 0.99；Kick 0.997 |
| Minibatch / UTD | 256 / 4 |
| 初始温度 | 0.1 |
| Target entropy | $-7/2=-3.5$ |
| Bellman entropy | 不加入 |
| Q ensemble | 10/2 REDQ，LayerNorm |
| Image/state latent | 512/64 |
| Visual encoder | 小 ResNetV2，stage depths=(1,1,1,1) |
| Demos | 每 critic batch 50% |
| Training | 异步 learner，不被 environment rate 限制 |
| 折扣单位 | 单步 $\gamma$，非 $\gamma^C$ |

论文报告测得的 optimizer steps/env step，而非假定一个固定实际比例。

仿真 RLPD 同样从头学 SAC actor；pretrained flow checkpoint 仅服务 observation preprocessing/reference evaluation，不贡献 learned policy。

### 11.2 DSRL / DSRL+RTC

冻结与本文相同的 prefix-conditioned SFT $\pi_{0.5}$，SAC 在 noise space 学策略：

$$
u\sim\pi_{\mathrm{noise}}(\cdot\mid s),
\qquad \epsilon=M\tanh(u).
$$

真机 actor 输出一个 32 维向量，沿 16 步 horizon tile。它不同于本文 filter 对每个 $H\times32$ Gaussian seed 做评分。

| 参数 | 真机 DSRL |
|---|---|
| $M$ | 1.0 |
| Critic | $Q(\operatorname{enc}(s),\epsilon)$ |
| Actor LR | $10^{-4}$ |
| Critic/temperature LR | $3\times10^{-4}$ |
| Discount | 0.99；Kick 0.997 |
| $\tau_Q$ | $5\times10^{-3}$ |
| Minibatch/UTD | 64/20 |
| $\alpha_0$ / target entropy | 0.01 / 0 |
| Bellman entropy | 不加入 |
| $C$ | 8 |
| Q / encoder | 10/2 REDQ；ResNetV2 (3,4,6,3)，512/64 latent |
| Demos | 不用于 DSRL 在线训练，缺少对应 noise labels |
| 非零 delay | 同样 RTC prefix inpainting，SAC noise 仅作用 postfix |

仿真 $M=1.5$，target entropy=0，无 Bellman entropy，无 demos。附录 C 描述了 no-delay、$d=4$+RTC、$d=4$ naive replanning 三种条件；主结果表列出 delayed DSRL 两个版本。

### 11.3 EXPO-FT / EXPO-FT+RTC

与本文对齐 learner 架构、network size、candidate counts、filter、optimizer 和 prior data。

- 普通 EXPO-FT delay-unaware，软件 $d=0$，但承担真实 inference/额外 latency。Pick 不加 100 ms 的任务例外以正文和附录 E 为准。
- EXPO-FT+RTC 使用与本文相同 delay 和优化参数。
- 本文的实时 edit/selection 使用执行前新观测，是比较机制中的重点。

RLPD/DSRL 用异步高 UTD learner，实际梯度更新量可高于 episode-update 的 EXPO 方法。论文称该差异偏向基线；不能把所有比较都写成严格同训练算力预算。

## 12. 前面讨论的集中澄清

| 问题 | 全文对应结论 |
|---|---|
| 是否先训练 RTC 版本策略？ | 真机先任务特定 prefix-conditioned LoRA SFT，再 online RL。 |
| RTC VLA 看哪个状态？ | $s_t$；候选完成后的 edit/action Q 看 $s_{t+d}$。 |
| $d=0$ 为何出现？ | Boot chunk、zero-delay reference、随机 prefix 的一个取值；需区分场景。 |
| $d=1,2,3,4$ 如何控制？ | 仿真显式设置执行 delay；Figure 6 对不同 delay 训练比较。 |
| 只改训练 mask 就模拟真实 delay 了吗？ | 没有；还需执行器按 delay 调度观测、旧 prefix 与新动作窗口。 |
| Online prefix 是否固定？ | 真机 boot 0 / 后续固定部署 delay；仿真每样本随机 0–4。 |
| RLPD 有 base VLA delay 吗？ | 没有，本文 RLPD actor 不调用 VLA。 |
| Zero-delay BC 是上界吗？ | 是参考，RL 可以超过它。 |
| Edit 是每步 30 Hz 调用吗？ | 实际每 replan 为 $C$ 步窗口生成 edit；真机 $C=8$。 |
| 使用新观测严格证明 Markov 了吗？ | 论文这样表述，但新观测本身不自动证明仅以物理状态就严格 Markov；队列/prefix 与视觉部分可观测性仍需考虑。 |
| 100k 是全部任务合计吗？ | 附录 C 明确是每 run 100k env steps。 |
| 1M transitions 是 1M updates 吗？ | 前者是离线数据规模，后者是优化次数。 |
| 本文有 ARLI 的延迟最优性定理吗？ | 没有；ARLI 是另一篇，不能混入其理论附录。 |

### 本地项目映射（补充）

此前代码核对到：

- C:\Users\Administrator\Documents\Obsidian Vault 中本笔记对应项目 D:\2026_intern\expo-ft。
- train_offline_rtc.py：离线 RTC actor training。
- expo_ft\agents\alg\rtc.py 中 RTCLearner.update_actor：调用 prefix-conditioned loss。
- expo_ft\agents\vla\pi05.py 中 train_step_p1_prefix：clean prefix、postfix mask、flow matching。
- scripts\dynamic_pick\offline_train.sh 示例为 25 episodes、batch 64、max delay 10、4000 gradient updates。
- process_droid_dataset 将轨迹逐时间步转成 transitions，总量为 $\sum_kT_k$。

这些项目示例不能替代论文 Kinetix 1M transitions 或 Table IV。本次以论文精读为主，没有重新全面审计代码仓库。

## 13. 优势、局限与复现重点

### 优势

- 保留 VLA 行为先验，同时在执行前响应最新状态。
- Base/edit 共同参与选择，使“保留原动作”成为可选项。
- Noise filtering 支持较大候选集，又避免每个 backup 全量解码。
- 比 RTC+RL 进一步提高真机表现，说明连续性与实时反馈是不同需求。
- 附录提供了候选数、update schedule、输入结构和 per-task delay，具备较明确复现入口。

### 局限与证据边界

- 仿真使用 symbolic state，不能直接当作视觉语言编码能力的证据。
- 真机每任务 30 trials，尚不足以证明长时间部署下的全部鲁棒性。
- 仍需 demos、task-specific success detectors、部分人工 reset。
- Balance/Kick 使用额外 detector-derived 状态，复现不能遗漏。
- 不同 delay 下的重新训练不自动证明未知、随机 delay 的免训练泛化。
- 公式（7）的方向、（10）–（11）的状态下标和 filter target 需对照实现。
- 若干 detector 阈值、演示量、SFT updates、frame spacing 等参数未完整报告。
- 基线计算安排不同，结果不能解释为每类资源都完全公平对齐。

### 复现优先检查

1. 推理起点、执行起点、replay next state 索引是否对齐。
2. Backup 是否用 $s_{t+C-d}$ 生成、$s_{t+C}$ edit/score。
3. Prefix 是否为实际承诺动作，截取是否为 $[d,d+C)$。
4. 仿真/真机 BC 是否采用各自正确的 prefix sampling 与数据筛选。
5. Flow interpolation、velocity target、Euler direction 是否一致。
6. Reward window、terminal mask、$\gamma^C$ 是否一致。
7. Rollout 64 candidates 与 backup 2 candidates 是否分开。
8. Action selection 是否用 target two-subsample minimum。
9. Base:critic 是否 1:20，SigLIP 是否按附录更新。
10. 评估是否保持训练 latency condition，并记录 env steps、gradient steps 和 wall-clock。

## 14. 对当前研究的启发与阅读判断

- **可直接借鉴**：先确保慢生成、快速编辑与环境时间对齐，再增加网络能力。
- **可对比验证**：固定 $C,d$、候选数和预算，仅切换 edit/critic 的 stale/fresh observation，隔离最新观测的收益。
- **可分析的效率问题**：比较 noise-filtered 与完整解码 backup，同时记录 FLOPs、wall-clock、env steps，区分算力与样本效率。
- **可研究的边界**：随机 latency、传感器延迟、队列错位、detector 误判、去除 privileged state、edit scale 对动态任务的作用。
- **是否值得精读**：**值得精读**。本文与当前 EXPO-FT 项目直接相关；公式（4）–（11）、附录 C–F 给出主要方法和复现线索。重点是信息时序、backup 和具体实验协议，而不仅是“大模型加小网络”的概括。

## 15. 原文定位索引

页码为本地 17 页 PDF 的物理页序。

| 内容 | 位置 |
|---|---|
| 动机与贡献 | Abstract、§I，pp.1–2 |
| RTC/EXPO 背景，式（1）–（3） | §III，pp.3–4 |
| 系统时序 | Figure 2，p.4 |
| Base/edit/select，式（4）–（6） | §IV-B，p.5 |
| 训练目标，式（7）–（9） | §IV-B，p.5 |
| Noise filtering，式（10）–（11） | §IV-B，p.6 |
| 主实验设置 | §V，pp.6–8 |
| 真机结果 | Table I，p.8 |
| Delay/speed | Figure 6、§V-D，pp.8–9 |
| Noise filter 消融 | 附录 A，p.12；Figure 7，p.13 |
| 仿真配置与结果 | 附录 B/C，p.12；Table II，p.13 |
| 真机任务/detector | 附录 D，pp.12–14 |
| 模型与优化 | 附录 E，pp.14–16 |
| Shared/task-specific hyperparameters | Table III，p.15；Table IV，p.16 |
| Baseline 实现 | 附录 F，pp.16–17 |
