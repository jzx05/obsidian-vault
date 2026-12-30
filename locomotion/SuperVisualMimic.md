## Motivation  :
An ==efficient== modelbased learning framework that trains image-conditioned humanoid controllers over **challenging terrains in a single stage**.

##  Motion and Terrain Generation
给定一个“*走 0.6 s → 以 run 接近 → 做 76 cm climb 技能 → 在箱顶停 0.8 s → 下来*”的场景，它每 0.1 s 在 locomotion 库里找当前最连贯的帧并混合，遇到技能就在技能库的进入帧里找最匹配的一帧、把技能完整播完、同时按相对位姿摆好障碍物；播出来 60 Hz 轨迹降采样到 50 Hz，再给每个障碍左右独立随机加宽生成 10 个地形 variant（前 8 训、后 2 测），最后过滤掉穿模/超过 16 个盒子的 clip 并留出测试集。

## Terrain-Aware Differentiable World Model

### Eq. (1)：世界模型形式

$$\hat s_{t+1} = f_\omega\big(\hat s_t,\; a_t,\; \xi,\; \phi(\hat s_t)\big)$$

- $\hat s_t$：71 维 gencoord 状态（root 位置 3 + 四元数 4 + 关节位置 29 + root 线速度 3 + root 角速度 3 + 关节速度 29）。
- $a_t$：29 维关节位置目标动作。
- $\xi$：仿真上下文（我们的 33 维：足底摩擦 1 + 躯干质心 3 + 关节标定偏置 29），每个环境在 startup 随机化并由 `SimContext.read()` 读出。
- $\phi(\hat s_t)$：body-centric 地形特征。

$f_\omega$ 是 3 层 2048 隐层的 MLP（LayerNorm + GELU），单步预测；在可见的状态表示空间里学==残差/更新==。
### 残差
世界模型看到的 rep_state 是 68 维：

$$s_t = [z,\ g_b,\ v_b,\ w_b,\ q_j,\ v_j]$$

其中 $z$ 是 root 高度（1），$g_b$ 是重力方向在 body frame 的表示（3），$v_b,w_b$ 是 body frame 下的 root 线速度/角速度（各 3），$q_j$ 是 29 个关节角，$v_j$ 是 29 个关节角速度。另有一个 7 维 aux_state = root 世界位置 + 四元数，用来做积分。

MLP 的输入是：`state_normalizer(rep_state)` + `action_normalizer(proc(action))` + $\xi$（33）+ 地形特征 $\phi$（192），输出是 **35 维**）：

$$\text{MLP 输出} = [\Delta v_b\ (3),\ \Delta w_b\ (3),\ \Delta v_j\ (29)]$$
### Body-centric terrain representation：Eq. (2) 与 Fig. 3

- 在机器人碰撞球中心、碰撞胶囊两端布置 $P=48$ 个 probe（挂在身体上，随前向运动学移动）。
- 每个 probe 计算到最近障碍物表面的有符号距离 $d_p$ 和表面法向 $n_p$。
- 4 维特征（$\rho = 0.25\,\text{m}$）：

$$c_p=\mathrm{clip}(d_p/\rho,-1,1),\quad f_p=\big[c_p,\ \mathrm{clip}(1-c_p,0,1)\,R(s)^\top n_p\big]$$

法向转到 root 坐标系并按距离衰减，远处地形权重接近 0。

- 拼接得 $\phi(s)=[f_1,\dots,f_P]$，4×48 = 192 维；只给世界模型和特权 critic，不给视觉策略（视觉策略只能通过深度图感知地形）。

在 1 个 iteration 里：采样阶段，每个环境读当前 $\hat s_t$ 算一次 $\phi$；在想象 rollout 里，世界模型每预测出一个新状态 $\hat s_{t+1}$，就立刻用预测状态重新算 $\phi(\hat s_{t+1})$，再输给下一步的 $f_\omega$，从而让模型能感知“我的手/脚快要碰到箱子了”。

### World model learning：Eq. (3)

$$\mathcal{L}_{\mathrm{WM}}(\omega)=\mathbb{E}_B\Big[\sum_{k=1}^{K}\ell(\hat s_{t+k},s_{t+k})\Big]$$

- 世界模型不学预测地形特征（几何已知，直接几何查询算出来），只学机器人状态演化。
- 多步自回归预测损失：从 buffer 采长度为 $K$ 的窗口真实状态-动作，滚动 $f_\omega$ 预测 $K$ 步状态，对所有步求加权 MSE。$\ell$ 是按通道分组的 Bryson 权重误差（root pos/ori、joint pos/vel）。
- 论文 Table 4：10 batches × 2,048 窗口 × 8-step 自回归；每 batch 一次优化器步进。
- 触发频率：replay ratio 16 → `num_envs/(10×2048×8)×16 = 0.4`，即平均每 5 个 iteration 有 2 个会做一次 WM 更新。

日志对应：`Loss/state` 是总损失，`Loss/root_pos`、`Loss/root_ori`、`Loss/joint_pos`、`Loss/joint_vel` 是各分组项；`WM Learning time` 是这 10 个 batch 的耗时（摊薄后约 0.1 s/iteration）。
