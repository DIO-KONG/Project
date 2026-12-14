# 混合神经渲染（生成式世界模型）下的实时 3D 点云重建探究指南

> **写作目的**：从 Wenhao 熟悉的「理想仿真环境」与「真实机器人/相机（运动噪声 + 玻璃尺度偏差）」时序深度重建经验出发，系统拆解 **生成式世界模型视频流（`LingBot-World 2.0`）** 这一全新第三范式的本质差异、独有失效模式、模型选型（重点对标 **`LingBot-Map 2.0`**）与可落地的 `server/recon_3d.py` 工程蓝图。

---

## 一、三大点云重建范式的本质差异（建立直觉映射）

你之前的两个经验都隐含了一个经典计算机视觉前提——**「镜头背后存在一个客观、刚性、唯一的真实三维世界 $W_{\text{true}}$」**。但在混合神经渲染（生成式世界模型）中，**这个前提第一次被打破了**。

| 维度 | 场景 1：理想仿真环境 | 场景 2：真实相机 / 机器人 | **场景 3：生成式世界模型流（本项目）** |
| :--- | :--- | :--- | :--- |
| **底层 3D 世界是否存在？** | 存在，绝对刚性且几何精确 | 存在，物理刚性（偶有动态物体） | **不存在显式 3D 网格！** 只有神经网络权重 + 18-latent KV-Cache 维护的「感知一致的隐式时空流形」 |
| **相机位姿（Pose）来源** | 引擎真值 $T_{\text{gt}}$，零误差 | 轮式里程计 / IMU / SLAM，含漂移与运动噪声 | **双信号分裂**：我们下发控制指令 $T_{\text{cmd}}$（Plücker Ray 软条件），但模型**实际渲染出的视角位移 $\hat{T}_{\text{render}}$ 与 $T_{\text{cmd}}$ 存在非线性滑移（Action-Geometry Slip）** |
| **尺度（Scale）特性** | 真实公制米（100% 已知） | 真实米，但玻璃/反光/弱纹理会诱发局部深度与尺度漂移 | **无绝对物理尺度（Pseudo-Metric）**：全靠前几帧视差建立相对一致的伪公制尺度，长序列可能缓慢漂移 |
| **成像噪声特征** | 零噪声 | 运动模糊、卷帘快门、镜头畸变、玻璃透射/反射 | **零运动模糊、理想针孔投影**；但存在 **VAE 解码高频闪烁（Flicker）** 与 **跨视角「弹性几何变形 / 回环瞬移」** |
| **世界突变事件** | 无 | 无 | **高频发生**：`reset` 切关卡、或 `composite_input(prompt=...)` 动态改写天气/场景时，旧几何瞬间作废 |

---

## 二、为什么「直接套用传统深度反投影」会在生成式世界里翻车？（5 大核心痛点）

1. **痛点 1：控制指令与视觉位移脱节（Action-Geometry Slip）**
   - 现象：玩家按住 `W` 下发了 `t_cmd = [0, 0, +0.5]`，但世界模型把 Plücker 射线当成**软引导**。遇到视觉上的窄门或墙面时，生成画面可能只前进了 `0.1` 甚至原地踏步；而在空旷天空场景里又可能一步滑出 `1.5`。
   - 后果：如果像仿真环境那样直接拿指令位姿 $T_{\text{cmd}}$ 把单目深度图反投影到世界系，会立刻出现严重的**重影双层墙（Double-Wall Ghosting）**！
   - **解法**：**绝不能盲信 $T_{\text{cmd}}$ 拼图**，必须使用自带在线视觉位姿估计的前馈流式重建模型（如 **`LingBot-Map 2.0`**），用模型从生成画面本身反推的 **视觉一致位姿 $\hat{T}_{\text{map}}$** 来反投影点云！

2. **痛点 2：神经世界的「弹性回环（Non-Rigid Loop Closure）」**
   - 现象：`LingBot-World 2.0` 的 `local_attn_size=18`（仅记忆最近 ~4.5 秒 + 首帧 `sink_size=6`）。当你转一圈 360° 回到原地时，刚才经过的石柱可能在世界模型里偏了 `0.4` 个单位，甚至材质/形状发生了轻微漂移。
   - 后果：传统 TSDF / 永久点云累积会在回环处堆满错位噪点，甚至把原本能走的路「堵死」。
   - **解法**：**带时间衰减与命中投票的动态体素哈希表（Temporal Voxel Hash Grid with Hit-Count Voting & Decay）**——只保留被多帧高置信度命中的体素，并对久未重观测的旧体素引入软遗忘（或随滑动窗口刷新），天然兼容神经世界的弹性漂移。

3. **痛点 3：扩散闪烁与天空/远景飞点（Diffusion Flicker & Sky Floaters）**
   - 现象：1.3B 蒸馏模型的 3D VAE 在边缘、云层、远景处会产生微小帧间闪烁，导致深度网络在天空/轮廓边缘吐出大量悬浮噪点，若直接做碰撞检测会导致玩家在空旷处「撞空气墙」。
   - **解法**：三重硬过滤：
     1. **置信度掩码**：利用 `LingBot-Map 2.0` 原生输出的 `depth_conf > τ` 剔除边界不确定像素；
     2. **深度截断 + 可选天空过滤**：截断 `[d_min, d_max]`（剔除极近噪点与无限远天空）；
     3. **体素投票（Voxel Consensus）**：一个 3D 体素至少被 $k \ge 2$ 个关键帧命中才升级为「有效障碍物（Solid Obstacle）」。

4. **痛点 4：热重置与动态 Prompt 场景变形（Map Invalidation）**
   - 现象：玩家按 `R` 重置关卡或触发 VLM 剧情事件（`composite_input(prompt=...)`），世界几何突变。
   - **解法**：在 `WorldEngine` 触发 `RolloutReset` 时同步给 `Recon3D` 发一个 `reset_map(hard=...)` 信号——切关卡/按 `R` 做**硬清空**，动态改天气 Prompt 则仅清空旧置信度缓存而保留基础轮廓（或重锚定）。

5. **痛点 5：算力共生约束（严禁拖垮 16 FPS 实时红线）**
   - 现象：当前 `WorldEngine` 在 Colab G4 上稳态 `0.78–0.83 s / chunk`（19.2–20.3 FPS），每 1 秒实时预算里只有 **`~170–220 ms` 的 GPU 空闲窗口**，显存还剩 **`~56.5 GiB` 空闲**。
   - **解法**：**严格异步降频关键帧旁路（Async Keyframe Sidecar, 1–2 Hz）**：
     - 绝对不要逐帧（16 FPS）跑 3D 重建！世界模型每个 chunk（1 秒 = 16 帧）本身视角变化有限，**每 chunk 仅抽 1–2 帧关键帧**送入独立线程（`maxsize=1` 丢旧队列），彻底与视频推流解耦。

---

## 三、一个被低估的巨大红利（你可以写进论文的核心 Innovation！）

在真实机器人场景里，「轮速计打滑」是个麻烦；但在生成式游戏里，**「指令位姿 $T_{\text{cmd}}$ vs. `LingBot-Map` 视觉位姿 $\hat{T}_{\text{map}}$」的双信号对比是一个绝佳的免费宝藏**：
1. **双源碰撞检测（Dual-Signal Collision Awareness）**：
   - **信号 1（几何视锥）**：把最新 3D 局部点云投影到当前相机前方安全锥（`|x| < w, |y| < h, 0 < z < d_safe`），直接算出 `nearest_obstacle_dist`；
   - **信号 2（视觉卡滞检测）**：若玩家按住 `W`（$\|t_{\text{cmd}}\| > 0.3$），但 `LingBot-Map` 实测连续帧视觉位移 $\|\hat{t}_{\text{map}}\| \approx 0$，说明生成世界自身已经把玩家「视觉卡墙」了！双信号融合能极大降低误报。
2. **闭环空间探索率（Exploration Coverage）**：
   - 直接统计动态体素哈希表中已观测体素（或 2D 鸟瞰投影占据栅格）的面积增长，作为游戏核心进度指标（`explored_ratio`）实时推给前端 HUD 与雷达小地图！

---

## 四、2026 模型选型对比（为什么首选 `LingBot-Map 2.0`）

| 方案 | 仓库 / 权重 | 依赖兼容性（对齐当前 G4） | 流式机制与接口 | 推荐定位 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 A（强烈推荐主线）**：**`LingBot-Map 2.0`**（2026-11 发布） | `Robbyant/lingbot-map-v2` / `robbyant/lingbot-map-v2-base-streaming` | **原生要求 `torch==2.8.0 cu128` + BF16**，与当前 G4 的 `lingbot-world-v2-realtime/.venv` **100% 零冲突同栈**！ | 原生 Python 流式 API：`stream.online(rgb_u8_hwc, persistent=...)`，直接吃内存 `uint8` 图像（零磁盘 I/O），**8 帧尺度锚定前缀 + 64 帧滑动窗口**，输出 `poses_c2w / depth / intrinsics / depth_conf`，原生输入 `512×288`（精确 16:9，完美匹配 `832×464`！） | **首选生产引擎**：与 `LingBot-World 2.0` 同出 Robbyant 实验室，叙事与技术栈完美统一 |
| **方案 B（消融对照备选）**：**`DA3-Streaming`** | `ByteDance-Seed/Depth-Anything-3` | Python 3.12 + PyTorch 2.8 | 基于 Chunk 滑窗 + `Sim(3)` 对齐（非常贴合你之前的经验），更适合离线/准实时长视频 | 极佳的 **Report Baseline / Ablation**，或当 `LingBot-Map 2.0` 出现依赖坑时的无缝备胎 |
| **方案 C（反面教材对照）**：单目深度 + 盲信 $T_{\text{cmd}}$ | `Depth-Anything-V2-Small` | 极轻（<10 ms） | 仅预测单帧相对深度，强依赖 $T_{\text{cmd}}$ 拼图 | **极适合放进 SIGGRAPH 报告做对比图**：直观展示 *Action-Geometry Slip* 导致的双层鬼影 vs `LingBot-Map 2.0` 的清晰点云！ |

### `LingBot-Map 2.0` 官方实证流式调用范式（极简，可直接嵌入 `server/recon_3d.py`）
```python
from lingbot_map2 import GCRStream

model = GCRStream.from_pretrained("robbyant/lingbot-map-v2-base-streaming").to("cuda").eval()
with model.create_stream() as stream:
    # 直接传入 WorldEngine._host_loop 产出的 HWC uint8 numpy 数组（无需写盘！）
    # 前 7 次调用仅缓冲，第 8 次调用完成尺度锚定并一次性返回前 8 帧的位姿与深度；
    # 此后每次调用立即返回当前帧的 poses_c2w, depth, intrinsics, depth_conf。
    pred = stream.online(rgb_hwc_u8, persistent=is_keyframe)
```

---

## 五、当前已落地的 `server/recon_3d.py` 工程架构（2026-12-14）

```text
WorldEngine._host_loop (16-20 FPS RGB uint8 on CPU, 严格 16:9 / 832x464)
   │
   ├──[初始化阶段（前 8 帧前缀，解决开局静止/纯旋转零基线退化）]：
   │     ① 开局 1.0 s 确定性纯平移校准微运镜（ΔX=+0.35, ΔY=0, ΔZ=+0.15，4 latents），
   │        结束后丢弃期间累计鼠标增量零顿挫交还控制（--disable-intro-sweep 可关）；
   │     ② 精确 rollout 索引采样 {0, 2, 4, 6, 8, 10, 12, 14} 喂入 8 帧前缀，并提供
   │        --use-raw-first-frame A/B 开关对照“原始首帧 vs VAE 往返第 0 帧”；
   │     ③ 缓冲前 8 帧真实 RGB，并用前缀 8 帧联合高置信度（depth_conf ≥ 1.5，兜底 top-20%）
   │        标定 d_ref；开启 --enable-metric-depth-anchor 时用首帧真值深度算绝对米制尺度 s_metric。
   │
   └──[稳态旁路 3 级 persistent 门控]：
         ├─ Tier 1 (Δt ≥ 0.35 或 Δθ ≥ 12° 且 < max_persistent_keyframes):
         │    persistent=True → 写入 KV-Cache 并积分体素（保护 64 帧滑窗与轨迹记忆）；
         ├─ Tier 2 (Δt ≥ 0.05 或 Δθ ≥ 3°):
         │    persistent=False → 仅 query_only/rollback 更新位姿与碰撞，不污染 KV 与体素票数；
         └─ Tier 3 (静止): 跳过，0 GPU 开销。
               │
               ▼ (独立线程 recon-3d-worker，通过独立非抢占 map_q 推送，绝不阻塞主循环)
   LingBot-Map 2.0 `stream.online(rgb_u8, persistent=...)`
         │  输出: poses_c2w, depth, intrinsics, depth_conf
         ▼
   Filtering & Temporal Voxel Hash Grid (CPU 向量化，~2-4 ms)
         ├─ 1. 置信度过滤 (depth_conf ≥ 1.5) + 自适应深度范围截断（按 d_ref 缩放）
         ├─ 2. 反投影至地图世界系 P_w = T_map @ K^{-1} (u, v, d)
         ├─ 3. 向量化单帧预聚合体素 (voxel_size = 0.015 * d_ref，np.unique+bincount 保证
         │     同帧多像素至多计 +1 票 view_hits) + 跨帧投票 (view_hits ≥ 2) + 滑动时间窗淘汰
         ├─ 4. 混合碰撞引擎 (世界系垂直躯干带 |Y_w - t_y| ≤ 0.18 * d_ref 排除地面，
         │     融合活跃体素前向安全锥 + 360° 机身周向包络 + 2 帧防抖近距贴墙通道 + Attack-Release EMA)
         └─ 5. 近景优先 + 全局均匀 snapshot() 下采样 (≤ 2000 点) + 探索率统计，
               pose_map_c2w[:3, 3] 同步乘以 output_scale
               ▼
   WebSocket `map_update`（v0.2 契约：points_xyz, points_rgb, pose_map_c2w,
         nearest_obstacle_dist, collision_risk, explored_ratio, d_ref 等）
         → 前端独立 3D 雷达视口渲染 + 软碰撞预警（不做硬锁死卡墙）！
```

### 已实现的 0 侵入对接链路
- `WorldEngine.register_3d_callback` 与 `register_reset_callback` 已全面接通 `server/ws_server.py` 与 `StreamingRecon3D`；
- 在 `ws_server.py` 中通过独立优先级队列 `map_q`（`maxsize=1`）推送 `map_update`，彻底与高帧率视频 `frame_q` 解耦隔离。

---

## 六、如何把这次「跨出舒适区」转化为 SIGGRAPH 报告里的杀手级亮点？

建议你在真机跑通 `server/recon_3d.py` 后，顺手记录以下 **3 组真实实验数据** 写入 `benchmarks/`，论文与答辩直接封神：

1. **实验 1：Action-Geometry Slip 定量观测**
   - 在同一段 60 秒交互轨迹中，对比指令轨迹 $T_{\text{cmd}}$ 与 `LingBot-Map 2.0` 视觉轨迹 $\hat{T}_{\text{map}}$ 的 `Sim(3)` 对齐误差与位移比值，用真数据证明「生成式世界为何不能依赖指令位姿直接拼图」。
2. **实验 2：同卡算力共生开销（Co-Location Profiling on RTX PRO 6000）**
   - 对比 `3D Recon OFF`（`19.2–20.3 FPS`, `38.5 GiB VRAM`）vs. `3D Recon ON (1–2 Hz)` 的实时帧率、单帧 3D 推理耗时与峰值显存，证明 **Bonus 3D 重建模块不会把系统拖出 16 FPS 实时红线**。
3. **实验 3：时序体素投票消融（Voxel Consensus Ablation）**
   - 对比「原始单帧累积点云」vs.「`depth_conf` + 体素命中投票过滤点云」的噪点比例与碰撞距离曲线稳定性（直观对比图放进 Report！）。

---

## 七、下一步实操：Colab G4 实机重测与参数调优（代码与 30 项单测已就绪）

1. **Step 1（同步 G4 代码与启动双流服务）**：本地 `git push origin main` 后在在线的 `csc4140-g4` 拉取最新提交，运行 `scripts/colab/run_server.py` + `scripts/colab/start_tunnel.py`，用 `scripts/test_ws_client.py --frames 160 --test-reset --quality 88` 复测 `wss://colab.diokong.com/v1/realtime_video/generate`；
2. **Step 2（`use_raw_first_frame` A/B 消融与点云导出质检）**：分别在默认（`False`）与 `--use-raw-first-frame` 下抓取开局 8 帧前缀与稳态轨迹，导出 `.ply` 点云对比初始 `d_ref` 稳定性、点云贴合度与颜色一致性；
3. **Step 3（碰撞/体素阈值调优与落盘）**：基于 G4 真实游玩序列检视 `collision_risk` 时序曲线（验证低头看地不误报、贴墙触发与开阔天空恢复 `8.0`），按需微调 `ReconConfig` 默认阈值，并将最新实测曲线与消融表格写入 `benchmarks/`。

---

## 八、附录：`LingBot-Map 2.0` 核心原理解析（基于 DA3 / VGGT / MASt3R 视角）

> 这部分直接从你熟悉的 **AgileX（准里程计）/ Unitree 机器狗（无/差里程计）+ DA3 / VGGT / MASt3R + 粗配准/精配准/局部地图/置信度筛选** 经验切入，快速吃透 `LingBot-Map 2.0` 的内部机制与工程用法。

### 1. 先给直觉定位：生成式世界 ≈ 「无里程计的 Unitree 机器狗」
- 在 AgileX 轮式底盘上，里程计足够准，深度网只需负责补几何；但在 Unitree 机器狗上，足端打滑/机身晃动让里程计几乎不可用，只能靠纯视觉（如 DA3/VGGT/MASt3R）自估位姿 + 局部地图配准。
- 我们的 `LingBot-World 2.0` 视频流**本质上就是「Unitree 机器狗」**：键盘/Plücker 指令（$T_{\text{cmd}}$）像机器狗的速度指令一样存在严重滑移，所以**视觉位姿必须由 3D 重建网络自己算**。

### 2. 它和你用过的 MASt3R / VGGT / DA3 核心区别在哪里？

| 维度 | MASt3R | VGGT / DA3（+ DA3-Streaming） | **LingBot-Map 2.0（Online Streaming）** |
| :--- | :--- | :--- | :--- |
| **原生注意力结构** | 双目成对（Pairwise）回归点图 | **双向全连接多视角 Transformer**（设计初衷是离线批处理） | **原生因果流式 Transformer（24 层交替帧内 Attention + 跨帧 GCA）** |
| **长序列怎么串起来？** | 外部全局对齐 / 位姿图优化 | 切重叠 Chunk → 外部 `Sim(3)` 对齐 + **你自己写的粗/精配准（ICP/FPFH）+ 配准分筛选 + 局部地图维护** | **模型内部用 FlashInfer Paged KV-Cache 原生维护时空记忆**，单帧前向直接输出全局一致坐标系下的 `poses_c2w` 与 `depth`，**热路径不再需要手写 Chunk 间 Sim(3)/ICP 配准！** |
| **长程漂移（公里级实测 ATE ↓）** | 依赖外部回环/BA | VGGT-Ω: `122.19 m` (KITTI) / `65.65 m` (VBR)<br>DA3: `183.50 m` (KITTI) / `81.69 m` (VBR) | **LingBot-Map 2.0 Online**: **`17.56 m`** (KITTI) / **`17.01 m`** (VBR) / **`6.17 m`** (Oxford) |
| **输出接口与坐标系** | 成对点图 + 匹配特征 | Chunk 深度/射线/外参 | 逐帧输出 **`poses_c2w [N,4,4]`、`intrinsics [N,3,3]`、`depth [N,H,W,1]`、`depth_conf [N,H,W]`**，**严格 OpenCV 坐标系（+X 右, +Y 下, +Z 前）**，与 `LingBot-World 2.0` 零转换直接对齐！ |

### 3. 核心架构：Geometric Context Attention（GCA）如何把「SLAM 局部地图」写进注意力里？

`LingBot-Map`（ECCV 2026 候选最佳论文）及其升级版 **`LingBot-Map 2.0`**（2026-11 发布，arXiv:2611.36099）本质上是把你以前在模型外部手写的「局部地图 + 关键帧管理」**端到端内化进了 24 层 Transformer 的 Paged KV-Cache 里**。每一帧图像会被切成 Image Tokens + Context Tokens（1 个 Camera Token + Register Tokens），在跨帧 GCA 中同时关注 **三层互补空间上下文**：

1. **Anchor Context（锚点上下文 = 8 帧初始化前缀 `scale_frames=8`）**
   - 相当于整个局部地图的「世界原点与尺度锁」。启动后前 8 帧（必须均为 keyframe）做联合编码，一次性锚定全局坐标系与伪公制尺度，之后所有新帧都直接对齐到这个锚点。
2. **Local Pose-Reference Window（局部稠密窗口，默认滑窗 64 帧）**
   - 保留最近关键帧的**完整稠密图像 Token**，提供高重叠度的局部几何匹配线索——**这就是模型内部自带的「隐式精配准（Implicit Dense Registration）」**！
3. **Trajectory Memory（全局轨迹压缩记忆，支持 ~320 关键帧）**
   - 把移出局部滑窗的历史帧压缩为极紧凑的 per-frame 上下文 Token 留在 Paged KV-Cache 中，在常数显存与算力下压制长程轨迹漂移。

> **关于开源权重的准确认知**：`LingBot-Map 2.0` 论文还提出了离线「几何上下文再巩固（GCR, 类似无位姿图的神经网络端到端全局 BA）」，但 Hugging Face 当前公开的 `robbyant/lingbot-map-v2-base-streaming` 是**纯因果在线流式 Base 模型（无 GCR）**——对我们这种**要求低延迟、不能暂停做全局回溯的实时交互游戏**而言，纯因果在线模型恰恰是最合适的版本！

### 4. 关键工程机制：你可以把自己擅长的「置信度门控」无缝嫁接进来！

`LingBot-Map 2.0` 的流式 API 有一个极其好用的事务性参数：**`persistent=True/False`**（且底层 FlashInfer KV-Cache 支持 `begin / write / run / commit / rollback` 语义）：
```python
# persistent=True  → 预测位姿与深度，并将该帧写入持久 KV-Cache（成为关键帧）
# persistent=False → 预测位姿与深度，但不污染 KV-Cache 与相机状态！
prediction = stream.online(rgb_frame, persistent=is_keyframe)
```
**这和你之前做的「配准分数置信度筛选 + 局部地图」经验完美契合**：
- **初始化阶段（前 8 帧）**：`not stream.ready` 时全部 `persistent=True`，1 秒内锁死初始坐标系与尺度；
- **稳态探索阶段**：
  - 按需抽关键帧写入 KV-Cache（例如每 1–2 个 world-model chunk 选 1 帧作为 `persistent=True`，确保 2.5 分钟游戏全程不超过 320 关键帧 RoPE 甜蜜区）；
  - 对于高频中间帧、或检测到 `depth_conf` 中位数异常偏低 / 画面剧烈闪烁的坏帧，可以只用 `persistent=False` 拿临时深度或直接丢弃，**防止生成式模型的偶发幻觉帧污染全局 KV-Cache！**
- **外部点云与碰撞层（保留你的后处理优势）**：
  - `LingBot-Map 2.0` 负责把「单帧 RGB → 全局一致的 `poses_c2w + depth + intrinsics + depth_conf`」一次算准（省掉你以前在 DA3 上最费时的粗/精配准与 `Sim(3)` 拼接）；
  - 你只需在 CPU 上接一层极轻量的 **`depth_conf > 1.5` 过滤 + 动态体素哈希投票（防闪烁/防弹性漂移）+ 前方安全锥碰撞距离 + 探索率统计**，即可把干净的点云与碰撞信号以 `< 40 KB/s` 通过 `map_update` 推给 Three.js 前端！
- **显存与速度提示**：
  - `stream.online()` 默认开启 `--compile` 加速，也支持 `--low-vram`（把历史 KV-Cache 卸载到 CPU RAM）和 `output_device="cuda"`；
  - 我们在 Colab G4 上还有 **~56.5 GiB 空闲显存**，完全可以把 KV-Cache 常驻 GPU 跑满全速，并把实测耗时与显存增量写入 `benchmarks/`。

