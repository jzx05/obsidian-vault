## Motivation  :
An ==efficient== modelbased learning framework that trains image-conditioned humanoid controllers over **challenging terrains in a single stage**.

##  Motion and Terrain Generation
给定一个“*走 0.6 s → 以 run 接近 → 做 76 cm climb 技能 → 在箱顶停 0.8 s → 下来*”的场景，它每 0.1 s 在 locomotion 库里找当前最连贯的帧并混合，遇到技能就在技能库的进入帧里找最匹配的一帧、把技能完整播完、同时按相对位姿摆好障碍物；播出来 60 Hz 轨迹降采样到 50 Hz，再给每个障碍左右独立随机加宽生成 10 个地形 variant（前 8 训、后 2 测），最后过滤掉穿模/超过 16 个盒子的 clip 并留出测试集。

## Terrain-Aware Differentiable World Model
