# 论文精读卡：JEPLO

## 输入覆盖范围

- 来源：Zotero storage 中的论文 PDF：`Yuan 等 - 2026 - JEPLO Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion.pdf`。
- 论文版本：arXiv:2609.15770v1，提交日期 2026-09-14。
- 覆盖级别：全文（8 页，含方法、奖励表、训练设置、仿真评估、真机实验、latent 分析和附录训练参数）。
- 阅读方式：对 PDF 正文和表格进行文本提取，并结合公式、图注和实验结果整理。
- 边界说明：这是 arXiv v1 预印本，不应将论文的 claim 直接视为已经经过同行评审的共识。论文声称开源代码、数据集和硬件设计，但本笔记只依据论文正文记录，不额外断言这些资源当前已经可复现可用。

## 标题

JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion

中文可译为：

> JEPLO：面向基于 LiDAR 的足式运动控制的联合嵌入预测学习。

JEPLO 是 `Joint-Embedding Predictive Learning for legged LOcomotion` 的缩写。

## 链接

- [arXiv:2609.15770](https://arxiv.org/abs/2609.15770)
- [项目代码、数据和硬件设计仓库](https://github.com/ASIG-X/JEPLO)
- 本地 PDF：`C:\Users\Administrator\Zotero\storage\ZH8WKN2K\Yuan 等 - 2026 - JEPLO Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion.pdf`
- Zotero storage 目录：`C:\Users\Administrator\Zotero\storage\ZH8WKN2K`

## 一句话结论

JEPLO 的核心不是把 LiDAR 扫描先建成一个显式的、全局对齐的高度地图，而是让 PE-JEPA 在 latent space 中预测未来的本体状态和 LiDAR 地形表示，再通过 concurrent teacher-student reinforcement learning 让部署时的学生策略从受限的本体感知和 JEPA 隐状态中恢复教师的控制相关表示。论文报告了在仿真和 Unitree Go2 真机上的楼梯、箱体、粗糙地形运动，并声称在 LiDAR 遮挡、稀疏和噪声条件下优于对比方法。

## 研究问题

### 论文试图解决什么问题

论文关注的是带环境感知的足式运动控制，特别是使用 Livox Mid-360 等非重复扫描 LiDAR 的四足机器人。

输入不是理想的、规则排列的深度图，而是存在以下问题的机载观测：

- 单帧 LiDAR 的地形覆盖不完整；
- 非重复扫描导致每一帧点分布稀疏且不规则；
- 直接累积多帧而不做运动去畸变，会产生几何错位；
- 机器人机身、计算机或传感器支架会造成视场遮挡；
- 深度观测可能受到噪声、延迟和临时缺失影响。

论文要回答的问题是：

> 能否不依赖 SLAM 或里程计建图，直接从本体感知、短时间 LiDAR 深度历史和动作历史中学习一个对足式控制有用、能够预测未来、并对 LiDAR 伪影具有一定鲁棒性的 terrain representation？

### 为什么这个问题重要

显式地图管线通常是：

```text
LiDAR 扫描
    -> 里程计 / SLAM
    -> 运动补偿和点云对齐
    -> 结构化高度图
    -> 地形感知和运动控制
```

这种管线的优点是地图具有明确的几何意义，但会增加：

- 计算开销；
- 系统模块数量；
- 对位姿估计和场景变化的依赖；
- 感知延迟和工程调试成本。

JEPLO 试图学习一个面向控制的隐式表示，重点不在于完整重建世界，而在于保留以下信息：

- 前方地形是否可通过；
- 地面是否升高、降低或存在台阶；
- 当前动作将如何改变未来观测；
- 哪些信息对于抬腿、落脚和机身稳定有用；
- 如何忽略暂时的遮挡和扫描缺失。

## 研究背景和核心假设

### 从 RGB-D 到非重复 LiDAR

已有感知运动方法更多使用 RGB-D 或结构化深度图。RGB-D 的优点是每个像素都有较规则的深度位置，适合直接输入 CNN 或 ViT。但 LiDAR 在黑暗环境和较远距离上更有优势，也可以提供较准确的空间几何。

问题在于，Livox 一类紧凑型 LiDAR 采用非重复、非规则扫描模式。单帧并不能保证覆盖完整的前方地面，因此 JEPLO 将最近的多帧原始扫描累积成深度图，但明确不做运动去畸变，让模型直接面对真实的传感器伪影。

### 从像素预测到 latent 预测

JEPA 的基本思路不是预测下一帧完整深度图，而是预测下一帧观测经过编码器后的 latent：

$$
z_t^o = f_o(O_t), \qquad z_t^d=f_d(D_t)
$$

$$
\hat z_{t+1}^o = g_o(h_t,A_t), \qquad
\hat z_{t+1}^d = g_d(h_t,A_t)
$$

其中：

- $O_t$：本体感知历史；
- $D_t$：LiDAR 深度历史；
- $A_t$：动作历史；
- $z_t^o$：本体感知 latent；
- $z_t^d$：外部 LiDAR 感知 latent；
- $h_t$：GRU 记忆状态；
- $\hat z_{t+1}^o,\hat z_{t+1}^d$：预测的下一时刻 latent。

论文的隐含假设是：对运动控制而言，预测任务相关的抽象表示比逐点重建未来深度图更合适，也更容易忽略 LiDAR 的偶然噪声、遮挡和不规则扫描。

## 核心方法

### 总体架构

JEPLO 由两个层次组成：

```text
PE-JEPA 世界模型
    本体历史 Ot + LiDAR 深度历史 Dt + 动作历史 At
                         -> 编码器 + GRU
                         -> JEPA 隐状态 ht
                         -> 预测未来本体和深度 latent

CJTS 控制训练
    特权教师输入 -> 教师编码器 -> 教师 embedding
    JEPA 隐状态 + 本体历史 -> 学生编码器 -> 学生 embedding
    教师或学生 embedding + 当前本体观测 -> 共享 actor -> 12 维关节位置动作
```

训练阶段：

- 教师编码器可以看到结构化局部高度图和 privileged state；
- 学生编码器只能看到部署时可获得的本体历史和 JEPA hidden state；
- 教师编码器通过 PPO 学习控制相关表示；
- 学生编码器通过 MSE 模仿教师 embedding；
- PE-JEPA 只通过自己的 latent prediction + SIGReg 损失学习。

部署阶段：

- 丢弃教师编码器；
- 丢弃局部高度图和 privileged state；
- 保留 LiDAR、PE-JEPA、学生编码器和 actor；
- 不需要 SLAM 或 odometry 来完成论文所述的速度跟踪部署。

### 机器人和 LiDAR 输入

论文把 Livox Mid-360 倒置安装在 Unitree Go2 前方，用于观察地形。有效视场被裁剪为：

- 水平前向视场：120°；
- 垂直视场：50°；
- 角分辨率：2°。

因此，球面投影后的深度图大小为：

$$
\frac{120^\circ}{2^\circ}\times
\frac{50^\circ}{2^\circ}=60\times25
$$

每个 elevation-azimuth 网格存储该角度单元内的最小点距离。输入深度图来自最近 5 个原始 LiDAR scan 的累积，且不做运动去畸变。

策略跟踪：

$$
v_{xy}^{cmd},\qquad \omega_z^{cmd}
$$

即平面速度和偏航角速度指令。策略运行在 50 Hz，JEPA 运行在 10 Hz。

## 模型 / 算法要点

### A. PE-JEPA 世界模型

本体感知、LiDAR 深度和动作分别使用不同历史窗口：

$$
O_t=o_{t-H_o+1:t},\qquad H_o=10
$$

$$
D_t=d_{t-H_d+1:t},\qquad H_d=2
$$

$$
A_t=a_{t-H_a+1:t},\qquad H_a=5
$$

本体感知向量 $o_t\in\mathbb R^{45}$ 包含：

- base roll-pitch rate $\omega_{xy}$；
- yaw rate $\omega_z$；
- projected gravity；
- 期望平面速度 $v_{xy}^{cmd}$；
- 期望偏航角速度 $\omega_z^{cmd}$；
- 关节位置 $\theta$；
- 关节速度 $\dot\theta$；
- 上一时刻动作 $a_{t-1}$。

编码器和记忆模块为：

$$
z_t^o=\operatorname{MLP}(O_t)\in\mathbb R^{32}
$$

$$
z_t^d=\operatorname{ViT}(D_t)\in\mathbb R^{64}
$$

$$
h_t=\operatorname{GRU}(z_t^o,z_t^d,h_{t-1})\in\mathbb R^{512}
$$

Depth ViT 使用：

- patch 大小为 $8\times4$；
- 6 个 Transformer layers；
- 4 个 attention heads；
- 128 维 embedding。

JEPA 预测头利用 GRU 状态和动作历史预测下一时刻 latent：

$$
\hat z_{t+1}^o=\operatorname{MLP}_o(h_t,A_t)\in\mathbb R^{32}
$$

$$
\hat z_{t+1}^d=\operatorname{MLP}_d(h_t,A_t)\in\mathbb R^{64}
$$

其重要含义是：未来观测不是只由地形决定，也由机器人将采取的动作决定。机器人向前走、左转或原地旋转时，下一时刻 LiDAR 看到的区域不同，因此需要学习 action-conditioned prediction。

### B. JEPA 预测损失

在 $T_{\mathrm{JEPA}}$ 个时间步和 $N_{\mathrm{env}}=4096$ 个并行环境上，作者使用单步 latent prediction loss：

$$
\mathcal L_{pred}
=
\frac{1}{(T_{\mathrm{JEPA}}-1)N_{\mathrm{env}}}
\sum_{t=1}^{T_{\mathrm{JEPA}}-1}
\sum_{n=1}^{N_{\mathrm{env}}}
\left(
\left\|\hat z^o_{t+1,n}-z^o_{t+1,n}\right\|_2^2
+
\left\|\hat z^d_{t+1,n}-z^d_{t+1,n}\right\|_2^2
\right)
$$

这里不是预测原始 $o_{t+1}$ 或 $d_{t+1}$，而是让预测 latent 接近真实下一时刻观测编码出的 latent。

### C. SIGReg 防止表示坍塌

单独使用 $\mathcal L_{\mathrm{pred}}$ 可能产生常数 latent：

$$
z_t^o=c_o,\qquad z_t^d=c_d
$$

这样预测器也输出同一个常数，表面上预测误差很小，但表示没有任何地形和运动信息。

为此，作者对本体和深度 latent 使用 SIGReg（Sketched Isotropic Gaussian Regularization）。对 latent rollout tensor：

$$
Z\in\mathbb R^{T_{\mathrm{JEPA}}\times N_{\mathrm{env}}\times l},
\qquad l\in\{32,64\}
$$

随机采样 $M=512$ 个单位球面方向 $u^{(1)},\ldots,u^{(M)}\in\mathbb S^{l-1}$，并做一维投影：

$$
q_t^{(m)}=Z_tu^{(m)}\in\mathbb R^{N_{\mathrm{env}}},
\qquad m=1,\ldots,M
$$

再用 Epps-Pulley 统计量 $\mathcal T(q_t^{(m)})$ 衡量投影分布与标准高斯 $\mathcal N(0,1)$ 的差异：

$$
\operatorname{SIGReg}(Z)
=
\frac{1}{T_{\mathrm{JEPA}}M}
\sum_{t=1}^{T_{\mathrm{JEPA}}}
\sum_{m=1}^{M}\mathcal T(q_t^{(m)})
$$

最终 PE-JEPA 损失为：

$$
\mathcal L_{JEPA}
=
\mathcal L_{pred}
+
\lambda\left[
\operatorname{SIGReg}(Z^o)+
\operatorname{SIGReg}(Z^d)
\right]
$$

其中 $\lambda=0.1$。注意，$\lambda$ 同时乘在本体和 LiDAR 两项 SIGReg 上。

直观上，$\mathcal L_{\mathrm{pred}}$ 要求表示可预测，SIGReg 要求表示不要塌缩为常数，两者共同构成世界模型训练目标。

### D. CJTS 教师-学生控制训练

教师编码器：

$$
z_t^e=\operatorname{MLP}(O_t,m_t,s_t)\in\mathbb R^{192}
$$

其中：

- $m_t$：局部高度扫描；
- $s_t$：特权状态。

学生编码器：

$$
\hat z_t^e
=
\operatorname{MLP}\left(O_t,\operatorname{sg}(h_t)\right)\in\mathbb R^{192}
$$

学生不能访问 $m_t$ 和 $s_t$，只能用部署可获得的 $O_t$ 与 JEPA hidden state $h_t$。

共享 actor 在两类环境中分别接收：

$$
a_t=\pi(o_t,z_t^e),\qquad \text{teacher environment}
$$

$$
a_t=\pi\left(o_t,\operatorname{sg}(\hat z_t^e)\right),
\qquad \text{student environment}
$$

critic 使用特权输入：

$$
V=V(O_t,m_t,s_t)
$$

学生模仿教师的损失是：

$$
\mathcal L_s
=
\frac{1}{T\,N_{\mathrm{env}}^s}
\sum_{t=1}^{T}\sum_{n=1}^{N_{\mathrm{env}}^s}
\left\|
\hat z_{t,n}^e-\operatorname{sg}(z_{t,n}^e)
\right\|_2^2
$$

停止梯度的位置对应不同的优化边界：

- 学生损失中的 $\operatorname{sg}(z_t^e)$：教师 embedding 作为固定目标，不由 $\mathcal L_s$ 更新；
- 学生输入中的 $\operatorname{sg}(h_t)$：$\mathcal L_s$ 不回传到 JEPA；
- actor 输入中的 $\operatorname{sg}(\hat z_t^e)$：PPO 梯度不回传到学生编码器。

令学生参数为 $\phi_s$、教师参数为 $\phi_t$、JEPA 参数为 $\theta_J$，则梯度路径为：

$$
\nabla_{\phi_s}\mathcal L_s\ne0,\qquad
\nabla_{\phi_t}\mathcal L_s=0,\qquad
\nabla_{\theta_J}\mathcal L_s=0,\qquad
\nabla_{\phi_s}\mathcal L_{\mathrm{PPO}}=0.
$$

因此训练分工为：

$$
\mathcal L_{\mathrm{JEPA}}\longrightarrow\text{JEPA}
$$

$$
\mathcal L_s\longrightarrow\text{Student Encoder}
$$

$$
\mathcal L_{\mathrm{PPO}}\longrightarrow\text{Actor, Critic, Teacher Encoder}
$$

这种解耦保护了 JEPA 的世界建模目标，也避免学生通过修改 JEPA 表示来投机降低蒸馏损失。

### E. 部署策略

训练时使用教师、学生和特权 critic；部署时只保留：

```text
LiDAR + proprioception
    -> PE-JEPA
    -> hidden state ht
    -> student encoder
    -> actor
    -> 12-D joint-position action
    -> onboard PD controller
```

机器人每条腿 3 个关节，策略输出 12 维目标关节位置，由低层 PD 控制器转换为电机控制量。

## 奖励函数和训练目标

论文采用相对简单的足式盲运动奖励，而不是显式要求策略重建完整地形地图。奖励项包括：

- 平面速度跟踪；
- 偏航速度跟踪；
- 机身姿态和角速度稳定；
- 关节加速度、功率和力矩惩罚；
- 机身高度约束；
- 动作变化率和动作平滑性；
- 不期望的身体接触惩罚；
- 关节位置限制；
- 髋、腿部默认姿态约束；
- 足端高度和水平速度 regulation。

其中，机身目标高度为：

$$
h_b^*=0.38\ \mathrm{m}
$$

论文的设计选择是：让感知表示通过控制回报间接学会任务相关性，而不是把高度图重建精度本身作为最终控制目标。

## 训练设置

### 地形和命令

- Rough、Discrete、Pyramid、InvPyramid：独立采样平面速度和 yaw 速度命令；
- Boxes、Steps：根据 terrain-dependent waypoint 生成身体坐标系下的 $v_{xy}^{cmd}$，根据 waypoint heading error 生成 $\omega_z^{cmd}$；
- 随机激活 in-place rotation，使机器人学习原地转向。

命令每 0.25 Hz 重采样。Direct mode 中，平面速度主要从非零区间采样，yaw 速度从 ([-2,2]) rad/s 采样；Waypoint mode 的速度约为 0.5 到 1 m/s。

### 域随机化和传感器扰动

动力学随机化包括：

- 质量偏移；
- base center-of-mass 偏移；
- 摩擦和恢复系数；
- 初始关节位置缩放；
- 0.25 Hz 的线速度和角速度外力扰动。

电机随机化包括：

- $K_p$；
- $K_d$；
- 关节零位偏移；
- 0 到 20 ms 动作延迟。

本体传感器加入：

- 角速度噪声；
- projected gravity 噪声；
- 关节位置和速度噪声；
- 每轴原点漂移。

LiDAR 加入：

- 距离噪声；
- 0.1 s 深度延迟。

### LiDAR 遮挡增强

每张 LiDAR 深度图随机加入 0 到 2 个圆形或矩形遮挡 mask，并且遮挡在时间上独立采样。这样模型不能简单根据前一帧推断当前遮挡位置。

作者的解释是：遮挡是短暂的、不可预测的传感器 corruption，PE-JEPA 的未来预测损失会惩罚模型对这些瞬态 corruption 的依赖，从而鼓励 latent 保留持久场景几何，抑制只与遮挡形状相关的特征。

### 教师和学生环境的课程引入

并行环境分配为：

$$
N_{\mathrm{env}}^s=1024,\qquad N_{\mathrm{env}}^t=3072
$$

总计 4096 个环境。

学生分支不是从训练第一步就完全参与：

1. $k<5000$：全部 rollout 使用教师分支；
2. $5000\le k<10000$：学生环境数从 0 线性增加到 1024，学生 PPO surrogate-loss 权重从 0 增加到 1；
3. $k\ge10000$：学生分支完整参与训练。

这是一个针对训练稳定性的 curriculum：先让教师策略学会基本运动，再逐渐让共享 actor 适应学生提供的不完美 embedding。

训练环境为 IsaacLab，LiDAR 按 Livox Mid-360 特性模拟，PPO 使用 RSL-RL。完整训练约需 12 小时，硬件为 NVIDIA RTX 6000 Pro GPU。

## 实验设置

### 仿真评估

作者使用独立的 MuJoCo 环境检验跨环境迁移，而不是只在 IsaacLab 训练环境内测试。

测试任务：

- 攀爬 0.5 m 箱体；
- 通过高度 0.2 m、步长 0.3 m 的楼梯；
- 楼梯任务随机采样机器人朝向，要求从任意方向上楼。

遮挡模式包括：

- Blob；
- Cross；
- Cut；
- Stripe。

其中 Stripe 用来近似真实机器人传感器 cage pillars 造成的遮挡。

对比方法：

- JEPLO；
- No-Prop：从世界模型输入中移除 proprioception；
- No-Occ：移除训练阶段的遮挡增强；
- PIE：替换 PE-JEPA，使用 implicit-explicit features、地形高度图重建和本体预测；
- WMP：替换 PE-JEPA，使用 DreamerV3 风格的 world model，重建深度和本体观测并预测未来 latent。

所有方法保留 CTS 教师-学生训练，并训练 15000 次迭代，以尽量把比较重点放在世界模型差异上。

### 仿真结果

论文报告每种方法在每个遮挡条件下 500 次试验的成功率均值和标准差。

楼梯任务：

| 遮挡 | JEPLO | No-Prop | No-Occ | PIE | WMP |
|---|---:|---:|---:|---:|---:|
| Standard | 59.2±8.3 | 34.2±6.1 | 34.2±6.5 | 54.8±6.4 | 57.8±6.6 |
| Blob | 59.8±5.6 | 36.2±7.8 | 13.0±4.1 | 55.4±6.0 | 50.2±6.2 |
| Cross | 60.2±5.5 | 42.8±8.1 | 14.8±4.4 | 49.6±5.4 | 41.0±7.1 |
| Cut | 39.6±7.4 | 37.4±7.0 | 16.4±6.1 | 23.2±5.3 | 31.4±6.6 |
| Stripe | 62.6±8.4 | 36.6±4.7 | 11.0±3.3 | 53.6±5.9 | 52.4±6.1 |

箱体任务：

| 遮挡 | JEPLO | No-Prop | No-Occ | PIE | WMP |
|---|---:|---:|---:|---:|---:|
| Standard | 100.0±0.0 | 99.4±1.3 | 95.0±1.4 | 56.2±7.9 | 7.8±3.2 |
| Blob | 57.6±9.1 | 8.8±3.8 | 12.2±5.5 | 6.0±3.5 | 33.6±7.0 |
| Cross | 50.2±9.6 | 7.4±3.4 | 5.8±4.8 | 4.0±1.9 | 30.8±4.7 |
| Cut | 20.0±5.3 | 11.4±5.6 | 3.4±2.8 | 1.2±1.4 | 15.0±5.1 |
| Stripe | 63.4±4.2 | 12.4±4.8 | 2.6±1.6 | 4.6±3.0 | 30.8±4.8 |

主要解读：

- JEPLO 在表中所有楼梯遮挡条件和所有箱体遮挡条件下都是最高或接近最高；
- No-Prop 的无遮挡成绩已经低于 JEPLO，说明本体历史对世界模型和任务性能有贡献；
- No-Occ 在遮挡条件下明显退化，支持遮挡增强有效；
- PIE 和 WMP 在高难度箱体任务上退化明显，说明简单的未来 latent 预测加 SIGReg 可能比直接观测重建更适合当前 LiDAR 退化设置；
- 这些结果证明的是当前实验设置下的鲁棒性，不等于 JEPLO 对所有传感器退化都具有普适优势。

### 随机扫描 mask 分析

作者进一步在 20 到 50 cm 箱体上，将深度图随机 mask 比例从 20% 增加到 80%。随着 mask 增加，所有方法都可能下降，但 JEPLO 的性能退化最小，且箱体越高时优势更明显。

这一趋势符合直觉：箱体越高，策略越依赖外部地形感知；此时 robust latent 的价值更大。

## 真机实验

### 硬件和运行方式

硬件：

- Unitree Go2 四足机器人；
- NVIDIA Jetson AGX Orin，64 GB；
- Livox Mid-360 LiDAR。

软件流程：

- perception process 从 Livox driver 接收点云；
- 通常累积 5 个连续扫描；
- 投影为 $60\times25$ 深度图；
- control process 接收深度图并控制机器人；
- policy 运行在 50 Hz；
- JEPA 运行在 10 Hz；
- ZeroMQ 用于进程间通信；
- ONNX Runtime + TensorRT 用于机载加速。

论文声称速度跟踪部署不需要 SLAM 或 odometry。

### 真机任务

论文展示了：

- 多方向楼梯通过；
- 楼梯上的原地旋转；
- 最高约 53 cm 箱体攀爬；
- 连续箱体攀爬；
- 斜向接近箱体；
- 黑暗环境中的箱体和楼梯运动；
- 约 7.5 m 以上的长楼梯；
- 不同几何形状的台阶。

在作者描述的测试环境中，机器人完成了箱体和楼梯的五次连续往返，不发生失败。

### 真机退化测试

作者通过物理方式模拟感知退化：

- 用胶带制造 cross 形状遮挡；
- 将默认累积的 5 帧减少为 1 帧，以模拟非重复 LiDAR 的稀疏输入。

机器人在这些条件下仍完成箱体和楼梯通过。这里的证据主要是成功的案例和定性展示，不是大规模真机统计结果，因此应避免把它解读成完整的真实世界鲁棒性 benchmark。

### 机载计算开销

Jetson 上的 profiling 结果：

- CPU：相对单核平均 12.4%；
- 内存：1.84 GB；
- GPU：7.35%。

这些数字支持“模型轻量、可以机载运行”的 claim。不过具体功耗、端到端延迟、TensorRT 版本和不同任务下的峰值资源没有在该段完整展开，复现时仍需核对。

### 数据集

论文声称发布 JEPLO dataset，包括：

- 5 个室内序列；
- 3 个室内-室外混合序列；
- 完整的 proprioceptive 和 exteroceptive 记录；
- 室内 6-DoF ground truth pose；
- 100 Hz 记录；
- 10 m×4 m 测试区域；
- 8 个 Qualisys Miqus M3 motion capture cameras。

## VI. Latent Analysis

这一节不是新增一个训练目标，而是事后分析 JEPA latent 中到底保留了什么信息，以及传感器退化时表示如何变化。

### 1. 遮挡对深度 latent 的影响

作者从 Rough、Steps、Boxes、InvPyramid 四种地形中各随机抽取 1000 张深度图，对每张图改变 mask 比例 $p_{\mathrm{mask}}\in[0,1]$，比较遮挡后的深度 latent 与未遮挡 latent：

$$
r(p_{\mathrm{mask}})
=
\frac{\left\|z^d(p_{\mathrm{mask}})-z^d(0)\right\|_2}
{\left\|z^d(0)\right\|_2}
$$

结果是：mask 比例越大，latent 距离总体越大；四种地形的趋势相近。

这说明：

- latent 不是对遮挡完全不变；
- 传感器信息损失会改变表示；
- 但作者关注的是这种变化是否仍在可控范围内，并且是否保留地形结构。

### 2. t-SNE 检查表示的结构稳定性

作者将深度 latent $z_t^d$ 和 JEPA hidden state $h_t$ 用 t-SNE 映射到二维。

对于 30%、60%、90% mask，保持干净观测生成的 reference embedding 坐标不变，再看遮挡样本的相对位置。

结果：

- 30% 和 60% mask 时，遮挡样本大多仍接近干净样本邻域；
- 90% mask 时出现明显偏离；
- 对 GRU hidden state，mask 从 episode 开始持续施加，以考虑递归记忆的影响。

这提供了定性的表示鲁棒性证据，但 t-SNE 不是严格的距离保持方法，所以不能单独证明高维 latent 中的全局几何关系完全稳定。

### 3. latent decoding / probing

作者冻结训练好的 PE-JEPA 和策略，额外训练两个 Transformer decoder：

$$
h_t\rightarrow20\times15\text{ local height map}
$$

$$
z_t^d\rightarrow\text{input depth image}
$$

每个 decoder 使用 192 维 embedding、3 层和 6 个 attention heads。

然后从时间 (t) 开始，使用记录的 policy action，通过冻结的 PE-JEPA 自回归 rollout 10 步，每步间隔 0.1 秒，再把预测的 latent 解码成未来深度图和高度图。

Fig. 12 展示的结果说明，预测 latent 能够反映箱体和楼梯的接近、攀爬时间以及地形交互过程。

关键边界是：这些 decoder 是训练完成后额外训练的 probing heads，不是 PE-JEPA 训练时直接优化的图像/高度图重建头。因此可以说“latent 中包含可解码的地形信息”，但不能说“JEPA 的训练目标就是精确重建高度图”。

## 主要结果

### 论文声称的主要收益

论文的主要 claim 有四个层次：

1. 方法层面：PE-JEPA 是用于非重复 LiDAR 感知足式运动的联合嵌入预测世界模型；
2. 训练层面：CJTS 可以把 JEPA、特权教师和可部署学生放在单阶段 pipeline 中共同训练；
3. 控制层面：系统可以在不依赖 SLAM/odometry 的情况下实现 LiDAR 感知运动；
4. 鲁棒性层面：在遮挡、稀疏和噪声条件下，JEPLO 比 PIE、WMP 以及消融版本更稳健，并能够迁移到 Unitree Go2 真机。

### 结果是否充分支持 claim

总体上，证据链是完整的：

- 有 PE-JEPA 与 PIE/WMP 的对比；
- 有 No-Prop 和 No-Occ 消融；
- 有不同 mask 比例的仿真退化测试；
- 有真机遮挡和稀疏测试；
- 有计算资源 profiling；
- 有 latent t-SNE 和 decoder probing。

但仍需保留以下判断：

- 仿真表格中的成功率是最强的定量证据，真机结果主要是案例展示和少量连续通过；
- latent 分析更多证明“表示中存在可解码信息”和“中等遮挡下表示结构较稳定”，不能单独证明因果鲁棒性；
- JEPLO、PIE、WMP 的网络规模、训练细节和实现等价性决定公平比较程度，论文只在正文给出了部分信息；
- 论文是 arXiv v1，结果仍需后续同行评审和独立复现验证。

## 优势

### 方法层面

- 将本体感知和外部 LiDAR 感知放进同一个 JEPA 世界模型，避免只看深度图而无法判断机器人自身运动状态。
- 预测 latent 而不是逐点重建深度，有利于把学习重点放在控制相关的地形动态上。
- 用 SIGReg 处理 latent collapse，这是联合嵌入预测中必要的表示约束。
- CJTS 让教师在 PPO 中持续改善，同时学生持续模仿，避免先固定教师再训练学生导致的 sensor gap。
- 通过 stop-gradient 明确隔离三个目标：PPO 训练教师和 actor，MSE 训练学生，JEPA loss 训练世界模型。
- 部署时不需要教师高度图、特权状态、SLAM 或 odometry，系统结构面向真实机载传感器约束。

### 实验层面

- 不只测试干净输入，也测试圆形/矩形遮挡、随机 scan mask、单帧稀疏 LiDAR、噪声和延迟。
- 使用独立 MuJoCo 环境检查从 IsaacLab 训练到另一仿真环境的迁移。
- 同时给出仿真成功率、真机案例、计算资源和 latent probing。
- No-Prop 与 No-Occ 消融能够分别对应本体感知和遮挡增强的贡献。

### 研究价值层面

- 为“无显式建图的 LiDAR 感知运动”提供了一条清晰路线：时序 latent 建模 + 特权信息蒸馏 + RL 控制。
- 将 JEPA 从图像/视频表征预测扩展到本体感知和 LiDAR 的联合世界模型，是对 embodied learning 的直接尝试。
- 通过 action-conditioned prediction 建模“动作改变未来观测”的关系，适合机器人而不是被动视频预测。

## 局限

### 证据不足处

- 预印本中没有完整展开所有网络层、训练 batch、学习率、优化器超参数和 PPO 配置，独立复现可能需要从代码补齐。
- 真机实验没有给出像仿真表格一样的大规模、多条件、带置信区间的成功率统计。
- 论文声称不需要 SLAM/odometry，但实验输入仍依赖固定传感器安装、短时间多帧累积、仿真和真实传感器管线的一致性；其适用范围需要更多平台验证。
- latent decoding 是事后训练 decoder 的 probing，不能作为 JEPA 完整重建能力的直接证明。

### 适用范围限制

- 目前验证对象主要是 Unitree Go2 和 Livox Mid-360，换成不同扫描模式、不同视场或不同足式机器人时，输入分布可能改变。
- 学生仍然依赖 JEPA hidden state 的质量；如果 LiDAR 长时间完全失效，或者地形超出训练分布，学生未必能恢复教师表示。
- 非重复扫描的短时间累积虽然不建图，但仍有固定窗口和固定角分辨率，不能等同于完全不使用时序空间信息。
- 训练地形主要是粗糙地面、离散障碍、金字塔、箱体和楼梯；泥泞、松软、湿滑、植被遮挡、动态障碍物等环境证据有限。
- 速度跟踪部署不需要 SLAM，不代表所有导航或全局定位任务都不需要 SLAM。JEPLO 解决的是局部感知运动控制，不是全局导航建图。

### 可能的失败场景

- LiDAR 被大面积遮挡或连续多帧没有有效点；
- 真实 terrain 与训练地形在几何、材质或接触动力学上差异很大；
- 机器人动作延迟、足端接触和摩擦超出随机化范围；
- 机身剧烈晃动使未经运动去畸变的多帧深度图发生严重错位；
- 高度图和 LiDAR 的可观测范围不足以提前看到高台阶或坑洞；
- JEPA hidden state 对 transient corruption 的抑制不足，学生将遮挡模式误认为地形结构；
- 长时间运行中 GRU 记忆积累错误，导致未来 latent rollout 漂移。

## 复现难点

### 数据和环境

- 需要 IsaacLab、RSL-RL、Livox Mid-360 风格非重复扫描模拟和 Unitree Go2 机器人模型；
- 真实数据涉及 Jetson AGX Orin、Livox driver、ZeroMQ、ONNX Runtime 和 TensorRT；
- MuJoCo 评估环境需要独立实现 LiDAR 和感知退化，否则无法复现论文的 sim-to-sim 测试；
- 需要准确模拟传感器安装、前向视场裁剪、五帧累积和 2°球面投影。

### 训练细节

- 4096 并行环境、PE-JEPA rollout、SIGReg 的 512 个投影方向会带来较高显存和吞吐要求；
- 教师/学生环境数量和 5000/10000 iteration curriculum 对稳定性可能很敏感；
- JEPA 10 Hz、policy 50 Hz、学生 stop-gradient、actor 输入 detach 等时间和梯度边界必须严格实现；
- 随机遮挡需要在时间上独立采样，不能简单复制同一个 mask，否则会改变论文设定；
- MLP latent 维度、ViT patch、GRU hidden size 和预测 rollout 长度必须与论文及代码一致。

### 评测细节

- 成功率必须按同样的地形高度、楼梯 rise/run、遮挡类型和 500 次 trial 统计；
- 需要区分 Standard、Blob、Cross、Cut、Stripe，不应只报告一个平均遮挡分数；
- 真实稀疏测试需要分别比较 1、3、5 帧累积，因为非重复扫描的覆盖率随帧数变化；
- latent analysis 中的 reference embedding、mask 比例和 t-SNE 随机种子会影响可视化；
- decoder probing 必须冻结 PE-JEPA 和策略，否则不能判断原 latent 中是否已经保留信息。

### 工程复杂度

该方法不是一个单一网络，而是多个训练和部署组件的组合：

```text
Livox scan preprocessing
    -> spherical depth image
    -> depth ViT
    -> proprio MLP
    -> GRU JEPA memory
    -> two prediction heads
    -> privileged teacher encoder
    -> deployable student encoder
    -> shared PPO actor / critic
    -> PD controller
```

复现最容易出问题的地方不是某个 MLP，而是数据频率、时间窗口、动作延迟、梯度 detach、教师/学生 curriculum 和真实 LiDAR 扫描分布之间的一致性。

## 对当前研究的启发

### 可直接借鉴

- 对非规则传感器输入，可以把“未来观测预测”从原始空间转到 latent space，避免把容量浪费在不可预测的扫描细节上。
- 对机器人世界模型，应同时编码外部观测和 proprioception，否则模型难以区分“地形变化”和“机器人自身姿态变化”。
- action-conditioned latent prediction 比被动的下一帧预测更适合控制：

  $$
  (\text{当前观测},\text{历史动作})
  \rightarrow
  \text{未来任务表示}
  $$

- 特权教师可以使用结构化 height map，部署学生只使用 JEPA hidden state，适合解决 sim-to-real 中的 observation gap。
- 训练时加入与真实硬件一致的瞬时遮挡、扫描稀疏和传感器延迟，比只做高斯噪声增强更有针对性。
- 用 latent probing 检验表示中是否保留地形信息，可以作为感知模块之外的解释性评估，但应与控制成功率分开报告。

### 可对比验证

- 与显式 elevation mapping 比较：在相同传感器和同样计算预算下，比较局部高度误差、控制延迟、爬台阶成功率和长期漂移。
- 与直接 depth reconstruction 比较：验证 latent prediction 是否真的比像素/深度重建更能提高遮挡和稀疏条件下的控制性能。
- 与 no-action prediction 比较：去掉 $A_t$，检验动作条件是否真正改善未来地形动态预测和运动控制。
- 与允许 PPO 更新 JEPA 的端到端版本比较，评估论文采用的 stop-gradient 解耦是提高稳定性还是牺牲了最终回报。
- 对学生输入做逐项消融：只用 $O_t$、只用 $h_t$、使用 $O_t+h_t$，分析 JEPA hidden state 与本体感知的互补性。
- 把训练中的随机遮挡分布与真实传感器 cage 遮挡分布分开测试，判断 robustness 是来自真正的表示不变性还是数据增强匹配。

### 可作为反例或边界案例

- JEPLO 说明“不建图”不等于“不使用空间记忆”：GRU hidden state 和五帧深度累积仍然构成短期时序空间记忆。
- latent 对中等遮挡保持邻域稳定，不代表对极端遮挡保持不变；论文自己的分析也显示 90% mask 会产生明显偏离。
- 高成功率不必然说明世界模型学到了正确几何，策略可能使用了训练地形、步态或接触动力学捷径，因此需要跨地形和跨动力学评估。
- 低机载资源占用是在特定硬件、TensorRT 和任务设置下测得，不应直接外推到任意机器人平台。

## 阅读判断

- 标签：值得精读
- 判断理由：论文与 LiDAR 感知、足式运动、世界模型、教师-学生蒸馏和 sim-to-real 直接相关；方法组合具有明确创新点，实验覆盖仿真退化、独立 MuJoCo、真机和 latent probing。最值得精读的是三个部分：

  1. PE-JEPA 为什么选择 joint proprio-exteroceptive latent prediction，而不是直接重建观测；
  2. CJTS 中 stop-gradient 和 teacher/student curriculum 如何避免训练目标冲突；
  3. 遮挡增强、非重复 LiDAR 模拟与真实 Go2 部署之间是否形成了可信的证据链。

## 术语速查

| 术语 | 含义 |
|---|---|
| Perceptive locomotion | 利用外部环境感知进行足式运动控制 |
| Proprioception | 机器人自身状态，如 IMU、关节位置和速度 |
| Exteroception | 外部环境感知，如 LiDAR 深度 |
| JEPA | 在 embedding space 中预测未来表示的联合嵌入预测架构 |
| PE-JEPA | 同时预测本体和 LiDAR 外部感知 latent 的 JEPA |
| CJTS | Concurrent JEPA-Teacher-Student，并行 JEPA-教师-学生训练 |
| Privileged state | 训练阶段可获得、部署阶段不可获得的特权状态 |
| Stop-gradient | 前向传递数值，反向切断梯度 |
| SIGReg | 防止 latent collapse 的各向同性高斯正则化 |
| Latent probing | 冻结表示后训练轻量 decoder，测试 latent 中保留的信息 |
| Mapping-free | 不依赖显式 SLAM/odometry 地图完成局部运动控制，不等于不使用任何时序记忆 |
