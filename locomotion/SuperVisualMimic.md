## Motivation  :
An ==efficient== modelbased learning framework that trains image-conditioned humanoid controllers over **challenging terrains in a single stage**.

![[90-Attachments/SuperVisualMimic/fig2.png]]

*Figure 2. Overview of Super Visual Mimic：A. Simulator；B. World-model fitting；C. Policy learning in imagination。*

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

## Joint Policy Optimization

### Policy architecture：Eq. (4)

$$z_t^m=\tanh\big(E_\theta^m(g_t)\big),\qquad z_t^v=\tanh\big(E_\theta^v(I_t,c_t,h_t)\big),\qquad a_t=D_\theta(z_t,h_t)$$

- 两个独立编码器 + 共享解码器：
   - motion tracker 编码器 $E^m$：输入参考目标 $g_t$（对应日志 `goal` 组，以及 `actor` 组里的本体历史）。
   - visual policy 编码器 $E^v$：输入深度图 $I_t$、方向命令 $c_t$、10 步本体历史 $h_t$（对应日志 `actor` 组 93 + 深度图 + `goal` 里的 command）。
- 两者输出 32 维 tanh 隐变量，进同一个 motor decoder $D_\theta$（MLP 2048-1024-512-256）出 29 维关节目标。共享 decoder 让两个策略的“动作技能”落在同一潜空间。
- 每个 iteration 的 4,096 个环境对半分（`slot_mix = motion 0.5 / vision 0.5`）：一半由 tracker 驱动，一半由 visual policy 驱动，共享 decoder。只有视觉那一半需要渲染深度图，渲染量减半。

### Decoupled depth rendering：Eq. (5)

$$I_t=\operatorname{sg}\big(\mathcal{R}(\hat s_{t-\ell_t})\big)$$

- 用 ray casting 对障碍物盒子渲染深度图；相机外参由机器人前向运动学得到；训练和想象 rollout 用同一个渲染器 $\mathcal{R}$。
- 对渲染做 stop-gradient：想象每步都更新深度图，但策略梯度只穿过可微世界模型和本体观测，不穿过渲染器，省掉渲染的巨额算力和显存。
- 为了 sim-to-real，渲染包含：机器人自身在视野里、深度噪声、相机位姿扰动、每张图延迟 $\ell_t \in \{3,4\}$ 个控制步（所以渲染的是 $t-\ell_t$ 时刻想象状态的深度图），以及 58×87 分辨率和 [0.3, 3] m 截断。

### Training objective：Eq. (6)

$$J(\theta)=\mathbb{E}\Big[\sum_{t=0}^{H-1}\gamma^t S_t\,r(\hat s_{t+1},a_t)+\gamma^H S_H V_\psi(\hat s_H)\Big]$$

在 1 个 iteration（触发更新的那个）里：

1. 从 replay buffer 采 B=4,096 个初始状态，连同它们的前序状态一起采样（初始化 10 步本体历史和延迟深度图历史），前 2,048 给 tracker、后 2,048 给 visual policy。
2. 想象 $H=32$ 步（不加探索噪声）：
   - 视觉半边每步用 $\mathcal{R}$ 渲染 $t-\ell_t$ 状态的深度图（stop-grad）；
   - 两边各自的编码器出 $z_t$，共享 decoder 出 $a_t=D_\theta(z_t,h_t)$；
   - 世界模型单步 $f_\omega(\hat s_t,a_t,\xi,\phi(\hat s_t))$，地形特征每步用预测状态重算；
   - 对参考轨迹算 motion-tracking 奖励 $r(\hat s_{t+1},a_t)$（root/body 位置姿态速度误差 + action rate + joint limit，日志里的 `Episode_Reward/*`）；
   - 用软终止概率 $p_k$ 得到存活概率 $S_t=\prod_{k<t}(1-p_k)$，加权的回报就是 Eq. (6)。
3. 对 $\theta$ 做反向传播（BPTT 穿过 $f_\omega$，不穿渲染器），一步优化器更新（Muon 更新 MLP 隐层权重矩阵，Adam 更新其余参数，lr $2\times10^{-4}$，梯度裁剪 global norm 1.0、element-wise 0.1）。
4. 特权 critic $V_\psi$：读完整状态 + 目标 + $\xi$ + 地形特征；对刚想象的 32 步用 $\gamma=0.99$、$\lambda=0.95$ 算 λ-return，然后 5 epochs × 4 minibatches 拟合 critic。最后状态的 $V_\psi(\hat s_H)$ 用来 bootstrap 回报。
5. Latent alignment：Eq. (7)

$$\mathcal{L}_{\text{align}}=\beta\sum_{t=0}^{H-1}\frac1d\Big\|z_t^v-\operatorname{sg}\big(z_t^m\big)\Big\|^2,\qquad \beta=0.1$$

只对视觉策略的想象 rollout 加，且只更新视觉编码器（tracker 一侧 stop-gradient）；把视觉隐变量拉向同状态上的 tracker 隐变量，抑制训练后期的性能退化。整体策略目标就是 $J(\theta)-\mathcal{L}_{\text{align}}$。日志里 `Policy/bc_loss` 就是它，`Policy/reward` 是 Eq. (6) 第一项，`Policy/value_function` 是 critic loss。

没有触发更新的 iteration（约占 3/5）：只做第 1 步的真实仿真采样 + 存 buffer。
