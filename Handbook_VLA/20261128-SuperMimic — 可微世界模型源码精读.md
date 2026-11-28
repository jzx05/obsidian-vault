---
title: "SuperMimic — 可微世界模型源码精读"
tags: [handbook, humanoid, world-model, motion-tracking, bptt, model-based-rl, supermimic, mjlab]
created: '2026-11-28'
source: "https://arxiv.org/abs/2610.28480"
status: read
related:
  - "[[20261022-ACT]]"
  - "[[20261111-π0 — openpi 源码精读]]"
---

# SuperMimic — 可微世界模型源码精读

> [!abstract] 核心思想
> SuperMimic 要训练一个人形机器人（Unitree G1）全身动作跟踪策略，但不用 PPO 在仿真器里试错，而是：一边用当前策略在 MuJoCo 里采数据，一边训练一个**可微的 MLP 动力学模型**（world model）；然后在这个模型里"想象"32 步 rollout，把跟踪奖励**直接对动作求梯度、沿时间反传（BPTT）**更新策略。整个系统只有**一个**世界模型，同时服务动作跟踪和速度指令两个任务。

> [!tip] Eureka Moment
> 网络只预测**加速度级的增量**（Δ根速度、Δ关节速度），位置和姿态全部用解析的半隐式积分推出来，奖励和终止也用解析公式（FK + 高斯核 + sigmoid 软阈值）写成可微函数。可学习的部分被压到最小，剩下的都是"物理先验 + 可微代码"——所以梯度能稳定地穿过 32 步想象 rollout 而不爆炸。

> [!info] 核对基准
> 代码读自本地 `supermimic` 仓库 `main@5fb9229`（2026-11-18，共 292 个提交，首个提交 2025-12-23）。依赖的兄弟仓库 `mjlab_research` 本地缺失，所以**没有跑过代码**，以下全部是静态阅读。arXiv 页面在本机网络下取不到，**论文里的实验数字没有核对**，本笔记不引用任何论文数字。维度推算假设 G1 为 29 个关节，标注「≈」的为推算值。文件路径相对 `src/supermimic/`。

## 🏗️ 架构与信息流

```text
                  ┌──────────────────── 真实仿真（mjlab / MuJoCo，4096 env）────────────────────┐
                  │  obs["full_state"]  obs["actor"]（带噪 proprio）  motion_cmd.time_steps        │
                  │        │                    │                          │                      │
                  │        ▼                    ▼                          ▼                      │
                  │   represent()          history 窗口             goal（未来 10 帧参考）          │
                  │        └──────────────► Actor（MultiEncoderAE）◄───────┘                      │
                  │                              │ action（确定性，无探索噪声）                      │
                  │                         env.step(action)                                       │
                  └──────────────────────────────┬─────────────────────────────────────────────────┘
                                                 │ 写入 (state, action, prev_action, motion_time,
                                                 ▼        terminated, truncated, sim_ctx)
                                     ReplayBuffer（每 env 1000 步环形）
                                  ┌──────────────┴───────────────┐
                    sample(8, 2048) ×10                  sample_start(4096) ×1
                                  │                               │
                                  ▼                               ▼
                    ① WorldModelLearner              ② PolicyLearner（BPTT / actor-critic）
                    多步自回归 rollout 8 步            WorldModelEnv.reset(start)
                    Bryson 加权 MSE                   for t in 32 步:
                    Muon + Adam                         a = actor(obs)
                                                        s' = Dynamics(s, a, sim_ctx)  ← 冻结但可微
                                                        r  = tracking_reward(s', ref)  ← 可微
                                                        p_term = sigmoid(...)          ← 可微
                                                      loss = -Σ γ^t·survival·r − γ^H·V(s_H) + aux
                                                      反传穿过 Dynamics 到 actor
```

### 一个训练迭代里发生的事

`runners/supermimic_runner.py` 的 `run()`：

1. `self.step()`：4096 个 env 各走 1 步，存进 buffer；更新归一化统计；更新 RSI 重置分布。
2. `should_train(step)` 决定本步要做几次更新（`Ratio` 类，见下）。
3. 每次更新 = 世界模型 10 个 batch + 策略 1 个 batch（都录成 CUDA Graph 重放）。
4. 每 `save_interval=1000` 步存 `world_model.pt` / `actor.pt` / `critic.pt` + ONNX，异步上传 W&B。

**replay ratio 怎么算**（默认值）：

$$
\text{ratio}=\frac{4096}{10\times2048\times8}\times16=0.4
$$

即每 2.5 个仿真步做一次更新。每次 WM 更新消耗 $10\times2048\times8=163{,}840$ 个 transition，乘 0.4 = 65,536 = $16\times4096$，正好让每条新采的 transition 平均被世界模型"看" 16 次。

### 系统组件对比

| 模块 | 文件 / 类 | 输入 | 输出 | 默认尺寸 |
|---|---|---|---|---|
| 状态表示 | `representations.py` `GenCoordRepresentation` / `MaxCoordRepresentation` | full_state | rep_state + aux_state（根位姿） | gencoord rep ≈ 68 维 |
| 动力学 | `models.py` `Dynamics` | 归一化 rep_state ‖ 归一化 proc(action) ‖ sim_ctx | 加速度级增量 → 解析积分 | MLP 2048×3，LN+GELU，bf16 |
| 仿真上下文 | `sim_context.py` `SimContext` | 当前 env 的 DR 参数 | 归一化到 [-1,1] 的向量 | 摩擦 1 + 质心 3 + 编码器偏置 29 ≈ 33 |
| Actor | `models.py` `MultiEncoderAE` | 每任务 goal + proprio 历史 | 关节动作 | 编码器/解码器 2048-1024-512-256，latent 32 |
| Critic | `build_mlp` | rep_state ‖ wm_goal ‖ sim_ctx（特权） | V(s) | 256-128 |
| 想象环境 | `envs/world_model_env.py` `WorldModelEnv` | 起始状态 batch | obs, reward, term_prob | — |
| 重置采样 | `runners/reset_sampling.py` `ReturnSampler` | 真实 rollout 的回报 | 动作片段各 bin 的重置权重 | — |

### 维度速查（gencoord，G1 29 关节推算）

| 量 | 布局 | 维度 |
|---|---|---|
| full_state | `[root_pos 3, root_quat 4, qj N, root_lin_vel 3, root_ang_vel 3, vj N]` | 13+2N ≈ 71 |
| rep_state | `[z 1, g_b 3, v_b 3, w_b 3, qj N, vj N]` | 10+2N ≈ 68 |
| aux_state | `[root_pos 3, root_quat 4]` | 7 |
| prediction | `[Δv_b 3, Δw_b 3, Δvj N]` | 6+N ≈ 35 |
| goal content | 未来 10 帧（步长 5，约 0.9 s 前瞻）× `[joint_pos, joint_vel]` | 20N ≈ 580 |
| wm_goal | content ‖ rel_pos(30) ‖ rel_ori rot6d(60) | ≈ 670 |
| actor_goal | content ‖ rel_ori(60)（**去掉 rel_pos**） | ≈ 640 |
| proprio sensor | `[projected_gravity 3, base_ang_vel 3, joint_pos_rel N, joint_vel N, last_action A]` | ≈ 93 |

maxcoord 版本：full_state = 13B，rep_state = 15B+4（每个刚体的局部位置、rot6d、线/角速度 + 根高度 + up 方向，沿用 ControlVAE 的 `state2ob`），prediction = 6B（每个刚体的 Δ线速度、Δ角速度）。

## 🔑 关键机制

- **加速度级预测 + 解析积分**（`GenCoordRepresentation.apply_prediction`）：MLP 只吐出 $[\Delta v_b,\Delta\omega_b,\Delta\dot q_j]$，然后：
  - 速度：$v' = v + \Delta v$；
  - 位置：$q' = q + (v + c\,\Delta v)\,dt$，其中 $c=\frac{d+1}{2d}$（$d$ = decimation），对应"恒定加速度下 $d$ 个半隐式欧拉子步"的合成系数；
  - 根姿态用四元数轴角积分，$z$、重力投影 $g_b$ 从积分后的位姿**推导**而不是预测。
  这样每个预测都对应一个运动学自洽的状态，网络不可能输出"位置和速度对不上"的东西。git 历史里 `89fc294 Predict joint accelerations and integrate the rest analytically` 是这条路线的关键提交。

- **世界模型多步训练 + 只监督"独立"通道**（`wm_learner.py`）：不是单步 MSE，而是从窗口第 0 帧出发自回归 rollout 7 步，与真值逐步比较，梯度穿过整个 rollout——这和策略训练时的使用方式一致，直接压低复合误差。损失按 **Bryson 规则**加权：每组通道权重 $1/\sigma^2$（$\sigma$ 是"可接受误差"，如关节角 0.1 rad、关节速度 3.14 rad/s、根位置 1 cm）。根姿态用旋转矩阵差乘 $\sqrt{1/2}$，使 $\tfrac12\|\Delta R\|_F^2 \approx \theta^2$，nominal 可以直接用弧度写。$z$、$g_b$、根速度都不单独打分，因为它们由积分后的根位姿决定，避免重复计分。

- **sim_ctx 条件化**（`sim_context.py`）：域随机化（脚底摩擦、躯干质心偏移、编码器偏置）的**真实取值**被读出来、按 DR 范围归一化到 [-1,1]，作为 Dynamics 的输入和 critic 的特权输入。一个世界模型覆盖整个 DR 分布，而不是学一个"平均"动力学。注意 `_global_entity_id`：DR 是按 mjModel 全局 id 写的，如果按资产局部 id 读，会**静默**读到一个没被随机化的邻居——这是个很容易踩的坑。

- **可微的想象环境**（`WorldModelEnv`）：
  - 奖励：`utils/tracking_reward.py` 逐项复刻 mjlab 跟踪任务的奖励——6 个高斯核项（全局根位置/姿态、相对身体位置/姿态/线速度/角速度），减去 action rate 和关节限位惩罚，乘 $dt$。身体目标会重新锚定到**预测的**根 xy + yaw 上（与 mjlab 的 `update_relative_body_poses` 一致）。gencoord 下身体位姿由 FK 算出；maxcoord 下关节角由**解析 IK** 反解（`utils/analytic_ik.py`，带阻尼的 atan2 保证梯度有界）。
  - 终止：不学"是否摔倒"的分类器，而是把真实终止规则（根高度误差、倾斜误差相对阈值）放进 sigmoid：$p=\sigma\big((\max(e_h/\tau_h, e_g/\tau_g)-1)/0.05\big)$，误差刚好等于阈值时概率 0.5。提交 `98ee3ec Terminate imagination on the real thresholds instead of a learned guess` 说明作者曾用学出来的终止头，后来换掉了。
  - 参考动作时间轴推进到片段末尾时钳住，不越界到下一段拼接的片段。

- **策略学习：BPTT + 可选 critic**（`learners/policy_learner.py`）：
  - 纯 BPTT：$\mathcal L = -\sum_{t<H}\gamma^t\,S_t\,r_t + \text{aux}$，$S_t=\prod_{k<t}(1-p_k)$ 是"存活概率"（survival masking），摔倒概率越大，后续奖励的权重越小，梯度也会推动策略降低摔倒概率。
  - 默认的 actor-critic 版本：再加 bootstrap $\gamma^H V(s_H)\,S_H$，$\gamma=0.99,\ H=32$。critic 在 actor 更新**之后**用这条（detach 过的）rollout 的 GAE($\lambda$=0.95) 回报拟合，5 epoch × 4 minibatch。$V$ 被钳到解析上限 $V_{max}=r_{max}/(1-\gamma)$，$r_{max}$ 是正奖励权重之和 × dt。
  - 稳定化：actor 的 Adam $\beta_2=0.95$（梯度尖峰后更快恢复），全局 norm 裁剪 1.0 之后**再做逐元素裁剪 0.1**。

- **多编码器 actor**（`MultiEncoderAE`）：每个任务一个目标编码器（motion：640 维参考窗口；velocity：3 维 $[v_x,v_y,\omega_z]$），输出 tanh 有界的 32 维 latent，共享一个解码器（latent ‖ proprio 历史 → 动作）。batch 被按 `slot_mix` 切成连续块，各块走各自编码器。辅助损失 **latent BC**：velocity 编码器的 latent 被拉向同一状态下 motion 编码器的 latent（anchor 侧 stop-grad，goal detach，只更新非 anchor 编码器）。直觉：速度指令只是"动作片段"的一个低维投影，让它落进同一个 latent 空间，解码器就能复用。默认 `slot_mix={"motion":1.0,"velocity":0.0}`，即**默认只训跟踪**。

- **基于回报的 RSI 重置**（`ReturnSampler`）：把参考动作时间轴切成 bin，用真实 rollout 估计每个 bin 出发的折扣回报 $V[b]$，重置分布 = 50% 均匀探索 + 40% softmax($-25\,V/V_{max}$)（集中在回报低的难点）+ 10% "keep"（按历史 focus 平方累积分配，防止学会的难点被遗忘）。需要 mjlab 的 `external` 采样模式。

- **sim-to-real 一致性的小心思**：
  - actor 默认只看部署时可得的 proprio（不含根线速度、不含 rel_pos），critic 和世界模型才用特权信息。
  - proprio 噪声只在一个地方定义（`PROPRIO_NOISE_HALF_WIDTHS`），真实仿真的历史环、想象 rollout 合成的传感器、mjlab 的观测配置都读它；mjlab 自身的 corruption 被关掉（`enable_corruption=False`），避免两处加噪。
  - 想象中合成的关节角会加上 sim_ctx 里的编码器偏置（maxcoord 的 `compute_wm_obs`），与真实传感器一致。
  - `history_length>1` 时，想象 rollout 的起始历史从 buffer 中取**真实前驱帧**（`sample_causal`），回合起点前的空位用最早一帧填充，与真实仿真重置时的 padding 方式完全一致。

- **性能工程**：WM 和策略的更新都通过 `CapturedUpdate` 预热 3 次后录成 **CUDA Graph** 重放；Dynamics MLP 和想象 rollout 中的 actor 前向走 bf16 autocast；`torch.compile` 包住 rollout / loss / env.step；隐藏层权重用 **Muon**（`torch.optim.Muon`，`match_rms_adamw`），首尾层和 bias/LN 用 fused capturable Adam；归一化器重写成原地 `copy_` 以保持 CUDA Graph 捕获的指针不变（`_CudaGraphNormalization`）。

## 📊 关键数据

| 维度 | 数值（代码默认值） |
|---|---|
| 机器人 / 仿真 | Unitree G1，mjlab（MuJoCo Warp），基于 `Mjlab-Tracking-Flat-Unitree-G1` |
| 并行环境 | 4096 |
| 世界模型 | MLP 2048×3，lr 2e-4，batch 2048 × 窗口 8，每次更新 10 batch |
| 策略 | actor 2048-1024-512-256，critic 256-128，想象 horizon 32，batch 4096 |
| 折扣 | γ = 0.99，λ = 0.95，终止软度 0.05 |
| replay ratio | 16（每 2.5 仿真步一次更新） |
| buffer | 每 env 1000 步 ≈ 4.1M transition |
| 默认动作数据 | W&B registry `lafan_run1_subject5`（LAFAN1 跑步片段） |
| 论文实验数字 | **未核对**（arXiv 页面不可达） |

## 🧮 补充：公式 / 推导

### 世界模型损失（Bryson 规则）

$$
\mathcal L_{\text{WM}}=\frac{\sum_g w_g\,d_g\,\text{MSE}_g}{\sum_g d_g},\qquad w_g=\frac{1}{\sigma_g^2}
$$

### 策略目标（actor-critic 版）

$$
J=\mathbb E\Big[\sum_{t=0}^{H-1}\gamma^t S_t\,r(\hat s_{t+1},a_t)\;+\;\gamma^H S_H\,\min\big(V(\hat s_H),V_{max}\big)\Big],\quad
\hat s_{t+1}=f_\theta(\hat s_t,\pi_\phi(o_t),c)
$$

$$
S_t=\prod_{k<t}(1-p_k),\qquad p_k=\sigma\!\left(\frac{\max(e_h/\tau_h,\;e_g/\tau_g)-1}{\kappa}\right)
$$

### 符号说明

| 符号 | 含义 |
|---|---|
| $\sigma_g$ | 通道组 $g$ 的 nominal error；$d_g$ 该组通道数 |
| $f_\theta$ | 冻结的世界模型（参与求导，不更新） |
| $c$ | 归一化的 sim_ctx（DR 参数） |
| $S_t$ | 软存活概率 |
| $e_h, e_g$ | 根高度误差、重力投影 z 分量误差；$\tau$ 为 mjlab 终止阈值，$\kappa=0.05$ |

### 直觉

PPO 用"打分 × log 概率"的似然比梯度，方差大、要海量样本；这里是**一阶（解析）策略梯度**：奖励对动作的导数直接沿着 $r \leftarrow \hat s_{t+1} \leftarrow a_t \leftarrow \phi$ 传回去，方差小得多。代价是梯度只在世界模型准确的区域可信，horizon 一长会爆炸或消失——所以 H 只取 32（0.64 s），剩下交给 critic bootstrap，再用逐元素裁剪兜底。

## 🧑‍💻 代码实现

### 核心代码

**① 想象 rollout + BPTT（`learners/policy_learner.py`，原文摘录）**

```python
def _train_batch(self, start):
  cfg = self.cfg
  obs = self.wm_env.reset(start)                     # 从 buffer 里的真实状态出发
  ret, aux_loss, survival = 0.0, 0.0, 1.0
  rollout = []
  for t in range(cfg.horizon):                       # H = 32
    with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
      actions = self._rollout_actor(obs).float()
    next_obs, reward, term_prob = self.wm_env.step(actions)   # 全程可微
    step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
    rollout.append(TensorDict(step, batch_size=reward.shape).detach())  # 给 critic 用
    ret = ret + cfg.gamma**t * survival * reward
    aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
    if cfg.survival_masking:
      survival = survival * (1 - term_prob)          # 软终止
    obs = next_obs
  ret = ret + self._bootstrap(obs, survival, term_prob)  # γ^H · V · survival
  loss = (-ret + aux_loss).mean()                    # 直接最大化回报
  grad_norm = _optimize_step(self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value)
  return {..., **self._fit_critic(rollout, obs), ...}
```

**② 世界模型前向（`models.py`）**

```python
def forward(self, rep_state, action, aux_state, sim_ctx):
  state_norm = self.state_normalizer(rep_state)
  action_norm = self.action_normalizer(self.proc(action))   # action*scale + offset
  x = torch.cat([state_norm, action_norm, sim_ctx], dim=-1)
  with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
    prediction = self.mlp(x).float()                        # 只输出加速度级增量
  return self._apply_prediction(aux_state, rep_state, prediction, self.dt)  # 解析积分
```

**③ 软终止（`envs/world_model_env.py`）**

```python
height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
# 单位四元数在机体系下的重力 z 分量 = 2(x²+y²) − 1
ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
tilt_error = (ref_gravity_z - root_gravity_z).abs()
normalized_error = torch.maximum(height_error / self._anchor_pos_threshold,
                                 tilt_error / self._anchor_ori_threshold)
return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)
```

### 官方实现对照

| 模块 | 官方文件 / 类 | 说明 |
|---|---|---|
| 训练主循环 | `runners/supermimic_runner.py` `SuperMimicRunner.run` | 采集 → WM 更新 → 策略更新 → 存档 |
| 状态表示 | `representations.py` | gencoord / maxcoord 两套；表示、积分、损失分组、FK/IK、奖励入口 |
| 动力学 & actor | `models.py` `Dynamics` / `MultiEncoderAE` / `build_mlp` | 所有 MLP 都是 Linear→LN→GELU |
| WM 训练 | `learners/wm_learner.py` | 多步 rollout + Bryson 加权 |
| 策略训练 | `learners/policy_learner.py` | `BpttPolicyLearner` / `ActorCriticPolicyLearner`，`gae_returns` 支持软 done |
| 优化器 & CUDA Graph | `learners/learner_utils.py` | `build_optimizers`（Muon+Adam），`CapturedUpdate` |
| 想象环境 | `envs/world_model_env.py` | 奖励、软终止、参考帧推进、历史 warm start |
| 奖励 | `utils/tracking_reward.py` | 复刻 mjlab 跟踪奖励 |
| 解析 IK | `utils/analytic_ik.py` | maxcoord 下由刚体旋转反解关节角/角速度 |
| 回放缓冲 | `replay_buffer.py` | 每 env 环形；`sample` 取不跨回合的窗口，`sample_causal` 取以某帧结尾的历史 |
| DR 上下文 | `sim_context.py` | 读真实 DR 参数并归一化 |
| 重置采样 | `runners/reset_sampling.py` | 回报驱动 RSI |
| 任务 | `tasks/env_cfgs.py`、`tasks/task_spec.py` | 注册 `SuperMimic-GenCoord-G1` / `SuperMimic-MaxCoord-G1` |
| 部署 | `runners/exporter.py` | 每个任务编码器各导出一个 ONNX，motion 版把参考片段烘进图里 |
| 可视化 | `scripts/play.py`、`scripts/viewers.py` | viser / 原生 MuJoCo，可实时切任务、拖速度滑条 |

### 自己动手

- [ ] 装好 `mjlab_research` 兄弟仓库后跑 `pytest`，重点看 `test_wm_termination.py`、`test_wm_loss_space.py`
- [ ] 用随机张量走一遍 `GenCoordRepresentation.apply_prediction`，验证零预测时状态按匀速外推
- [ ] 把 `horizon` 从 32 改成 8 / 64，观察 `Policy/grad_norm` 和回报曲线
- [ ] 关掉 `survival_masking` 或把 `termination_softness` 调到 0.5，看摔倒率变化
- [ ] 对比 `sampling_mode=uniform` 与 `return`

## 🧩 局限与失败模式

- **模型偏差被利用**：策略对世界模型求导，会主动寻找模型预测错误、奖励虚高的区域。代码里的对策是：持续在线采数据重训 WM（replay ratio 16）、短 horizon、critic 上限钳位、梯度逐元素裁剪；但没有模型集成或不确定性惩罚。
- **数据只来自当前策略**：采集时没有动作噪声（`7e94b07 Drop the action noise in data collection`），探索全靠 DR、proprio 噪声和 RSI；WM 在策略从未访问过的状态上可能完全不准。
- **接触被 MLP 隐式学习**：没有显式接触模型，脚底碰撞这种不连续事件对平滑 MLP 是难点，梯度在接触切换附近可能不可信。
- **终止只看根高度和倾斜**：原任务的末端执行器位置终止（`ee_body_pos`）被删掉了，自碰撞奖励也被删掉了，想象环境里不会惩罚这些。
- **速度任务默认关闭**：`slot_mix` 默认 velocity=0，多任务能力需要手动打开。
- **工程耦合**：依赖私有/研究版 mjlab（`external` 采样模式、`motion.fk`、`motion.body_state` 等接口），离开它难以复现；CUDA Graph 要求所有被读张量原地更新，改代码时容易触发 "a captured tensor moved"。
- 超过 15k 帧的多片段数据集不导出 ONNX。

## 💭 心得

1. **"可学的越少越好"**：把能写成解析式的都写成解析式——积分、FK/IK、奖励、终止——世界模型只负责最难建模的那一块（接触力造成的加速度）。这和 π0 把 VLM 冻结、只训练 action expert 是同一种思路：把学习容量花在刀刃上。
2. **用同一个目标训练和使用世界模型**：WM 用多步 rollout 训练、策略用多步 rollout 求导，训练分布和使用分布对齐；损失权重用 Bryson 规则直接写成"物理上可接受的误差"，可解释、好调。
3. **一阶梯度 vs 零阶梯度**：PPO 只知道"这个动作好不好"，BPTT 知道"往哪个方向改多少"。代价是对模型精度敏感，所以需要短 horizon + critic，这就是 SHAC / Dreamer 一类方法的共同折中。
4. **"一致性"是 sim-to-real 的主线**：噪声只定义一次、历史 padding 与真实环形缓冲一致、编码器偏置也加进合成传感器——大量代码不是在做新算法，而是在保证"训练时 actor 看到的东西 = 部署时看到的东西"。
5. **工程即性能**：CUDA Graph + bf16 + compile + Muon，这些在 model-based RL 里不是锦上添花——想象 rollout 每步都要过 2048×3 的 MLP 和 FK，不做这些吞吐撑不住 replay ratio 16。
6. 与 VLA 主线的关系：这是"低层全身控制器"，正好可以放在 VLA 下面当执行层——VLA 输出参考动作或速度指令，SuperMimic 风格的跟踪器负责平衡和执行；多编码器 + 共享 latent 的设计就是为"多种上层指令接口"准备的。

## 🔗 关联

- 后续：[[DreamerV3]]、[[SHAC — 可微仿真短 horizon 策略学习]]
- 相关概念：[[World Model]]、[[BPTT]]、[[Motion Tracking]]、[[Domain Randomization]]、[[Muon 优化器]]
- 论文笔记：[[ControlVAE]]、[[robotic_world_model]]
- 对照：[[20261111-π0 — openpi 源码精读]]（同样是"冻结大部分、只学关键部分"）

## 📚 参考

- 论文：https://arxiv.org/abs/2610.28480
- 项目页：https://supermimic.github.io
- 代码：https://github.com/HybridRobotics/supermimic（依赖 https://github.com/HybridRobotics/mjlab_research）
- 借鉴：ControlVAE（maxcoord 表示）、robotic_world_model、DreamerV3
