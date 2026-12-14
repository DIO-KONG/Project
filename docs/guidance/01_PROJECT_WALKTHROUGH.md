# `@Project.pdf` 深度精读与技术路线规划

> 本文档对应原始作业文档 `Project.pdf`（共 8 页）：*Computer Graphics Final Project: Real-Time Interactive Generative Game with LingBot-World 2.0 (1.3B)*，逐节提炼硬性约束、评分权重、模型机制、部署路线与针对本团队的最优破题方案。

---

## 一、项目核心定位与硬性红线

### 1. 基本信息
- **目标基础模型**：`robbyant/lingbot-world-v2-1.3b-causal-fast`（1.3B 参数，12 个注意力头，蚂蚁集团 Robbyant 团队 2026 年 9 月开源，基于 Wan2.2 架构，论文 *Infinite Worlds with Versatile Interactions*, arXiv:2607.07534）。
- **协议限制**：CC BY-NC-SA 4.0（仅限非商业学术研究；衍生代码需署名并保持相同协议）。
- **AI 辅助政策**：**允许且鼓励**使用 AI 编码助手、生成式资产工具及运行时 LLM/VLM Agent，但**强制要求提交 `AI_Usage_Log.md`**，且答辩时**全员必须能手推数学并独立解释核心 CG 代码与真实 Profiling 数据**。

### 2. 绝不能踩的“零分/低分红线”
`Project.pdf` 反复强调两个核心否决项：
1. **不能只是上游脚本的“被动步行模拟器（passive walking-simulator）”**：必须在神经视频流之上深度融合**经典计算机图形学（CG）技术**（$SE(3)$ 相机运动学、异步双缓冲与延迟掩盖、传统 2D/3D 光栅化前景混合合成、自定义 GLSL Shader、或实时 3D 空间重建与碰撞/小地图）。
2. **不能没有“闭环游戏机制（closed-loop gameplay）”**：纯世界模型只会根据动作预测像素，不会原生维护 HP、得分、背包、碰撞或胜负条件；必须构建完整的目标 → 交互 → 反馈 → 胜负/重置闭环。
3. **不能同步阻塞 UI 线程**：模型每 ~0.98–1.8 秒才吐出 1 个 16 帧 chunk，必须实现异步解耦的 Producer–Consumer 缓冲管线。
4. **不能提交数 GB 权重到 Git，不能加速剪辑演示视频，不能伪造 Benchmark 数据**。

---

## 二、评分细则逐项拆解（100 分 + 10 分 Bonus）

| 评分维度 | 权重 | 官方考核重点 | 本团队满分解法 |
| :--- | :---: | :--- | :--- |
| **1. 实时流式管线与稳定性** | **30%** | 成功部署 `1.3b-causal-fast` + 异步帧缓冲；连续交互游玩 **≥2 分钟** 无 OOM、无 UI 卡死；操控响应灵敏 | Colab G4 (`sm_120`, 96GB) 跑 `lingbot-world-v2-realtime` 16+ FPS 核心 + WebSocket 推流 + 本地 Ring Buffer/Frame Pacer，实测稳定运行 3~5 分钟 |
| **2. CG 技术集成深度** | **25%** | $SE(3)$ 相机运动学、混合 3D 光栅化前景 + 神经背景合成、自定义 GLSL 后处理 Shader、Homography/光流延迟掩盖、或 3D 深度/点云重建 | **方向参考（具体选型由线 B 自主决定）**：① 显式 $SE(3)$ 相机物理；② 相机空间 3D 前景光栅化（如机甲座舱/仪器）+ 自定义光照与实时背景光色耦合；③ 2D Homography 延迟掩盖 + 轻量 GLSL 空间清晰化（如 AMD CAS）；④ 消费 `LingBot-Map 2.0` 的独立 3D 点云视口 |
| **3. 游戏设计、创意与状态闭环** | **25%** | 超越自由漫游；清晰的目标、交互反馈、UI/HUD 打磨、自动化状态判定（VLM 裁判 / 动态 Prompt 导演 / 解谜推进） | **方向参考（具体题材与规则由线 C 自主决定）**：基于实时 3D 探索率 + 容错软碰撞护盾消耗 + 扫描/VLM 判定 + 动态 Prompt 世界演变 + 胜负结算与 `R` 键 `< 1 s` 热重置构建完整闭环 |
| **4. 技术报告、Profiling 与现场答辩** | **20%** | 首块延迟、稳态 FPS、峰值 VRAM 严谨实测表格；清晰架构图；流畅 Live Demo；答辩口试准确推导 | 提前做真实消融（步数/分辨率/插帧/KV 窗口/是否开 3D 重建）并记录时间戳日志；全员背熟 $SE(3)$、针孔投影、Homography、GLSL 与异步队列架构 |
| **5. Bonus 技术创新** | **+10%** | (a) 自定义 Kernel/量化加速；**(b) 耦合 `LingBot-Map` 实现 3D 碰撞感知导航**；(c) 多模态控制（语音/姿态/VR） | **直取 (b) 项 Bonus**：借你 VGGT/DA3/主动建图经验，利用 G4 96GB 剩余 65GB 显存，同卡部署 `LingBot-Map` 流式 3D 重建，驱动**实时碰撞预警 + 3D 点云/体素探索小地图**！ |

---

## 三、目标模型机制深解（答辩与调优必懂）

`LingBot-World 2.0 (1.3B)` 基于 Wan2.2 因果扩散架构，采用 **Chunk-by-Chunk（分块因果生成）** 机制，每个 chunk 生成 **16 帧 `832×480`（或 `832×464` 对齐潜空间）RGB 视频**：

```text
输入: [4 个相机位姿 (每 4 帧 1 个 SE(3)) + 文本 Prompt + (仅首块) first_frame 种子图]
  │
  ▼  1. 初始化潜空间高斯噪声: shape = (16, 4, 58, 104)  [4 个压缩潜帧 -> 对应 16 RGB 帧]
  ▼  2. 4 步蒸馏因果去噪 (1.3B DiT): 噪声水平 100% → 94% → 83% → 63%
  ▼  3. 因果 KV-Cache 写入 (0% 噪声再前向 1 次):
        维护 sink_size = 6 锚点帧 + local_attn_size = 18 滑动窗口 (抑制长时程结构漂移)
  ▼  4. 分块 FP16/BF16 Wan VAE 解码: 4 潜帧 → 16 连续 RGB 帧
```

### 必须注意的 4 个底层工程细节
1. **权重拼装大坑（Critical Pitfall）**：
   - `robbyant/lingbot-world-v2-1.3b-causal-fast` **仅包含 1.3B DiT 权重**！
   - T5 文本编码器、Wan2.1 VAE 和 Tokenizer 与 `robbyant/lingbot-world-v2-14b-causal-fast` 共享，必须通过 `--assets_dir` 传入。
   - **省流量/省盘关键技巧**：只需从 `14b-causal-fast` 仓库选择性下载 **7 个共享文件**（`Wan2.1_VAE.pth`, `config.json`, `models_t5_umt5-xxl-enc-bf16.pth` 及 `google/umt5-xxl/` 下 4 个 tokenizer 文件），合计总下载仅 **~15 GB**；切忌直接整仓 `download 14b-causal-fast`（会多下几十 GB 14B DiT）。
2. **显存峰值与 OOM 陷阱**：
   - 全量 FP32 一次性解码整段 rollout 峰值达 **30.7 GB**，长游玩必炸显存。
   - 改为分块 FP16/BF16 解码后，峰值稳定在 **26.4 GB**（T5 放 CPU 可进一步压至 ~22–24 GB）。
   - **对照你的显卡盘点**：
     - 本地 `RTX 4070 Laptop (8 GB)`：跑不动 1.3B 实时推理，但极适合做 **60 FPS CG 前端 + 本地轻量 Shader/光流/Homography**。
     - 远程 `RTX 5080 (16 GB)`：原生 26.4 GB 会 OOM，即使强行 T5 CPU + int4 KV-Cache 也会极度逼仄且掉速；更适合做 **辅助算力节点（如独立跑 VLM / DA3 / RIFE / 离线渲染）**，不建议做 LingBot-World 主推理卡。
     - **Colab G4 (`RTX PRO 6000 Blackwell, 96 GB, sm_120`)**：**天选主推理卡**！不仅 96 GB 显存毫无 OOM 压力，还能同卡塞下 `LingBot-Map`（~6–10 GB）+ 轻量 VLM/CLIP（~4–8 GB），依然富余 50+ GB 显存！
3. **相机控制双接口**：
   - **显式 $SE(3)$ 位姿模式**：`poses.npy` 形状 $(N_{\text{poses}}, 4, 4)$，为 camera-to-world 变换矩阵 $T_{c2w} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix} \in SE(3)$，每 4 视频帧采样 1 个位姿；`intrinsics.npy` 为归一化针孔内参 $(f_x, f_y, c_x, c_y)$。在 `lingbot-world-v2-realtime` 中可通过 `pipe.pose_provider` 每块动态注入！
   - **实时动作与动态 Prompt 模式**：支持 WASD/Shift/QE/视角旋转（45°/s），以及 mid-session 动态事件 Prompt（如通过 `composite_input` 实时将晴朗遗迹变为雷暴、召唤传送门或冻结熔岩）。
4. **首帧延迟优化技巧**：
   - `lingbot-world-v2-realtime` 支持环境变量 `LINGBOT_VAE_STREAM=1` 和 `LINGBOT_DECODE_FIRST=1`，可在 $x_0$ 刚出完立刻在独立 CUDA Stream 逐潜帧解码发出，把单块首帧吐出时间提前 **~0.5 秒**。

---

## 四、三条官方路径对比与本团队最优融合架构

| 维度 | Pathway A: `lingbot-world-v2-realtime` | Pathway B: SGLang Diffusion / FlashDreams | Pathway C: 官方 `Robbyant/lingbot-world-v2` | **推荐：A + B 融合架构 (Hybrid)** |
| :--- | :--- | :--- | :--- | :--- |
| **单卡实测 FPS** | **16.1 FPS (0.98 s/chunk)** on 5090 | 6.45 FPS (SGLang) / 8.65 FPS (FlashDreams) | 6.0 FPS (2.68 s/chunk) | **≥16 FPS**（G4 Blackwell `sm_120` 预编译轮子） |
| **前端灵活性** | 默认本地 Pygame 窗口，云端无显示器 | MessagePack WebSocket，任意本地 60 FPS 前端 | 离线脚本为主 | **WebSocket 推流 + 本地 60 FPS WebGL/ModernGL 前端** |
| **动态 Prompt** | 需小改 `LiveSource` 支持重编码 T5 | 原生支持 `composite_input` | 原生支持但速度慢 | 在 G4 端保留 T5（96GB 显存充裕），支持热更新 Prompt Embedding |
| **3D 重建耦合** | 需自行挂载 `frame_sink` | 需在服务端或客户端旁路挂载 | 官方搭配 `LingBot-Map` | 在 `LiveSource` 的 `frame_sink` 回调中直接把 GPU/Host 帧送入同卡 `LingBot-Map` |

### 推荐系统总体架构图（方向参考，详见 `05_ARCHITECTURE_DECISION_RECORD.md`）

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                Google Colab G4 (RTX PRO 6000 Blackwell, 96 GB)             │
│                                                                            │
│  [1] World Engine (~18-20 FPS)         [2] 3D Perception Sidecar (~97ms/f) │
│   lingbot-world-v2-realtime (sm_120)    LingBot-Map 2.0 (Streaming Recon)  │
│   - FP8 DiT + SageAttention 2.2         - 1s 校准8帧前缀 + 3级 persistent 门控│
│   - FP16 Chunked VAE (832x464)          - 输出体素投票 3D 点云 + T_map      │
│   - pose_provider 接收 SE(3) + Prompt   - 输出碰撞风险 + 探索覆盖率          │
│                     │                                    │                 │
│                     └──────────┬─────────────────────────┘                 │
│                                ▼                                           │
│                 [3] Async WebSocket Server (:30000)                        │
│                  MessagePack v0.2: frame (WebP+遥测) + map_update (3D点云)  │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │  Cloudflare Named Tunnel (WSS, ~6.2-6.8 Mbps)
                                 │  wss://colab.diokong.com/v1/realtime_video/generate
┌────────────────────────────────▼───────────────────────────────────────────┐
│        本地浏览器 60 FPS 混合前端 (client/, WebGL2 + Three.js + Vite + TS)  │
│                                                                            │
│  [4] 异步背景层 (2三角形全屏Quad)       [5] 相机空间 3D 前景 & Shader 方向  │
│   - 独立接收解包 + 有界环形缓冲          - 相机绑定 3D 前景 (避免背景世界系穿帮)│
│   - 背景纹理按原生 16-20 FPS 更新        - 可选: 帧光色耦合光照 / Homography / │
│   - 不阻塞 60 Hz 渲染循环                - 可选: 轻量 GLSL 空间清晰化 (如 CAS) │
│  [6] 唯一显式 3D 视口 (map_update)     [7] 闭环游戏状态 & 强制性能 HUD      │
│   - 直接用 LingBot-Map 2.0 坐标系绘制    - 软碰撞护盾预警 / 探索率 / 扫描交互 │
│   - 3D 彩色点云 + 视锥体 + 轨迹          - 胜负结算 / R键热重置 / 实时遥测 HUD │
└────────────────────────────────────────────────────────────────────────────┘
```

> **备选保险策略**：若某天 Colab G4 临时排队（极少见，但 Google 动态算力池偶发），可无缝切至 **SGLang / Pathway A on Colab L4（24 GB, 1.94 CU/hr, T5 放 CPU）** 或使用本地 **Mock Replay Server** 保证前端队友开发零中断。

---

## 五、高可行性选题方向参考（仅定方向，具体游戏设计与 CG 算法由团队讨论决定）

> **说明**：以下仅作为一个高可行性的参考范例（避免在神经背景里放世界系 3D 物体导致滑步与遮挡灾难），**不限制具体题材、美术风格、前景造型或前端 CG 算法选型**；详细技术边界见 [`05_ARCHITECTURE_DECISION_RECORD.md`](./05_ARCHITECTURE_DECISION_RECORD.md)。

### 参考方向示例：**第一人称机甲/座舱神经世界勘探（如《泰坦陨落》座舱思路）**
- **核心思路**：
  1. **相机空间前景规避世界系断裂**：玩家处于相对相机位置固定的第一人称载具座舱（或手持设备）内，前景 3D Mesh 永远在最前方，彻底避开神经背景缺 Z-buffer 与 `12.6% Action-Geometry Slip` 带来的穿帮问题；同时可利用每帧背景的全局白平衡/光色分析反哺前景光照，消除“贴纸感”。
  2. **容错型 3D 点云雷达与软碰撞（直击 Bonus +10%）**：后端 `LingBot-Map 2.0` 输出的 `map_update` 作为全系统唯一显式 3D 世界系，在独立 3D 视口（如车载雷达屏）中渲染实时点云与探索率；碰撞风险经多帧平滑后驱动**软预警/护盾损耗**（不做容易因噪点误判而卡死玩家的硬墙锁死）。
  3. **轻量化本地 60 Hz CG 增强（具体算法由线 B 自主选择）**：神经背景按原生 `16–20 FPS` 异步刷新（不做 4× RIFE/DLSS）；前端可按需选用 2D Homography 旋转延迟掩盖、轻量纯 GLSL 空间清晰化（如 AMD FidelityFX CAS）及自定义光照/状态着色器。
  4. **闭环玩法与动态事件（具体规则由线 C 自主设计）**：可围绕探索率、异常扫描/VLM 判定、动态 Prompt 环境演变、胜负结算与 `R` 键 `< 1 s` 热重置构建完整可玩闭环。

---

## 六、最终交付物清单与答辩准备红线

### 四大必交物
1. **可复现源代码仓库**：清晰目录、`requirements.txt` / 启动脚本、`README.md`；**禁止提交模型权重**，提供下载脚本与可配置路径。
2. **实机演示视频（2–3 分钟，MP4）**：**必须 1.0× 原速无加速、无剪辑**，画面中必须可见实时性能 HUD（FPS、chunk 延迟 ms、队列深度、按键/输入叠加），演示至少一次从开始到胜/负结算的完整闭环。
3. **技术报告（4–6 页，SIGGRAPH 风格 PDF）**：系统架构图、CG 数学与 Shader 细节、闭环游戏机制、定量 Profiling 与消融表（首块延迟、稳态 FPS、峰值 VRAM、带宽/端到端 RTT）、失败案例分析（如快速转身导致视野漂移及如何通过角速度限幅 + Homography 缓解）。
4. **AI 披露日志（`AI_Usage_Log.md`）**：记录所用编码助手/模型（如 Pi + Gemini）、种子图与运行时 Agent 关键 Prompt、以及你们**手动定位并解决的核心工程 Bug**。

### 答辩全员必会推导清单（提前分工互相抽查）
- $SE(3)$ 刚体位姿更新：$T_{c2w}^{(t+1)} = T_{c2w}^{(t)} \cdot \exp(\hat{\xi}\Delta t)$，右手/左手坐标系转换与俯仰/偏航欧拉角防万向锁。
- 针孔相机内参矩阵 $K$ 与纯旋转单应性延迟掩盖推导：$H = K R_{\text{rel}} K^{-1}$。
- 异步 Producer–Consumer 环形缓冲的背压（Drop-oldest vs Block）权衡及帧节拍（Pacing）算法。
- 自定义 GLSL Fragment Shader 核心公式与 Alpha 混合方程（`C_out = α C_fg + (1 - α) C_bg`）。
- 真实 Profiling 数据的采集口径（CUDA Event / `time.monotonic()` / `torch.cuda.max_memory_allocated()`）。
