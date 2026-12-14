# 架构方向与技术边界备忘录（Architecture Decision Record）

> **更新日期**：2026-12-14  
> **适用对象**：全体成员（Wenhao / Member B / Member C）及各自使用的 AI 编程助手  
>
> > **重要声明（方向指导，非死板规定）**：  
> > 本文档**仅规定总体架构方向、实测物理边界与前后端接口契约（[`../protocol.md`](../protocol.md) v0.2）**，**不对具体游戏题材、玩法规则、视觉美术风格或前端具体 CG 算法选型（如具体超分/着色/光照/后处理算法实现）做任何硬性规定**。  
> > 下文提到的机甲座舱、AMD CAS、全局光色耦合、探索/扫描玩法等均为**高可行性参考方向**；最终细节由各模块负责人与用户充分沟通讨论后自主决定。

---

## 一、从实测中确立的 5 条硬性物理与工程事实

以下结论来自 Colab G4 真实压测日志（[`../../benchmarks/`](../../benchmarks/README.md)），任何前后端设计都应基于这些事实展开：

1. **云端世界模型只接受 `first_frame + prompt + SE(3)`，只输出原生 `16–20 FPS`、`832×464` 的 2D RGB 视频流**：
   - 实测 Colab G4 + Cloudflare Named Tunnel（`wss://colab.diokong.com/v1/realtime_video/generate`）双流端到端稳态 **`18.36 FPS`、`6.17 Mbps`、热重置 `349.5 ms`**（单流最高 `20.29 FPS / 6.77 Mbps`）。
   - `colab ssh -L` 实测受 Jupyter 中继限速仅 `0.14–0.38 Mbps`，**仅保留用于远程调试，实时推流统一走 Cloudflare Tunnel**。
2. **神经背景与前端不存在共享的显式 3D 世界系**：
   - `LingBot-World 2.0` 输出没有 Z-buffer、没有场景 Mesh/法线/光照，且实测存在 **`12.6%` Action-Geometry Slip**（`benchmarks/g4_lingbot_map2_probe.json`）。
   - **架构结论**：世界模型管世界模型的出图，前端管前端的 60 Hz 渲染与前景；**唯一自洽的显式 3D 世界系来自云端旁路 `LingBot-Map 2.0` 输出的 `map_update`**。
3. **端到端存在 `~1.44–1.54 s` 的 `key → pixel` 因果块延迟**：
   - 前端渲染循环必须以 **60 Hz 异步解耦** 运行（网络停顿永不冻屏），并可自主选择客户端延迟掩盖手段与即时前景反馈来改善操作手感。
4. **`832×464` 原生分辨率受限于 1.3B 蒸馏潜空间分布**：
   - 源分辨率不可在云端强行翻倍；建议保持源流 `832×464`（WebP 质量 `85–88` 保留纹理），在本地 GPU 侧按需采用轻量 2D 空间上采样/清晰化或视窗构图策略。
5. **点云重建具备实用价值但天然存在噪声与伪尺度**：
   - `LingBot-Map 2.0` 同卡单帧 `~96.8 ms`，在多视角体素投票（`hits ≥ 2`）下达到 `83.9%` 共识率，但仍受非刚性回环、天空噪声与开局静止退化影响；
   - 后端现已落地**开局 `1.0 s` 确定性侧移校准微运镜 + 稳态 3 级 `persistent` 门控 + 向量化真多帧体素投票 + 世界系垂直躯干带去地面混合碰撞**（以及可选的 `--enable-metric-depth-anchor` 首帧真值深度绝对米制标定），前端在消费碰撞信号时仍建议优先采用**软告警/护盾扣血**，避免残余噪点卡死玩家。

---

## 二、总体架构拓扑与四条诚实耦合通道

```mermaid
flowchart LR
    subgraph Client["本地 60 FPS 前端 (client/, WebGL2 + Three.js + Vite + TS)"]
        IN["玩家输入 & SE(3) 控制"]
        BG["背景画布 Pass\n(2三角形全屏Quad + 异步Ring Buffer\n+ 可选视点延迟掩盖/空间清晰化)"]
        FG["前景 3D 光栅化 Pass\n(相机空间前景 Mesh + 自定义光照 Shader)"]
        RADAR["独立 3D 几何视口\n(消费 LingBot-Map 2.0 点云与位姿)"]
        HUD["闭环游戏状态 & 实时性能 HUD"]
    end

    subgraph Cloud["云端 Colab G4 (RTX PRO 6000 96 GB, server/ws_server.py)"]
        CTRL["StreamingControl\n(OpenCV 相对 SE(3), <=45 deg/s)"]
        WORLD["LingBot-World 2.0 (1.3B)\n18-20 FPS, 832x464 WebP"]
        MAP["LingBot-Map 2.0 Sidecar\n~1-2 Hz 3D点云 + T_map + 碰撞/探索率"]
    end

    IN -->|"① 控制指令 (WSS MessagePack)"| CTRL
    CTRL --> WORLD
    WORLD -->|"② 2D RGB 视频流 (frame)"| BG
    WORLD -->|"异步关键帧"| MAP
    BG -.->|"③ 可选: 帧光色/亮区分析反哺前景光照"| FG
    MAP -->|"④ 唯一真实 3D 世界系 (map_update)"| RADAR
    MAP -->|"软碰撞风险 & 探索率"| HUD
```

四条清晰的跨端耦合线：
1. **输入控制通道**：前端按键或 $SE(3)$ 相对位姿 → `server/control.py` → `LingBot-World 2.0`（若前端用 OpenGL/Three.js 发送 `se3_pose`，须做输入指令轴向基变换 $T_{\text{cv}} = B T_{\text{gl}} B^{-1}$）。
2. **异步视频流通道**：`LingBot-World 2.0` 原生 `16–20 FPS` RGB 帧 → 前端 60 Hz 异步 Ring Buffer → 2 三角形全屏 Quad 纹理渲染。
3. **可选光色视觉耦合通道**：前端可从每帧神经背景实时提取全局白平衡/上下半球环境光色（及主亮区方向），驱动 3D 前景光照 Shader，消除“贴纸感”。
4. **唯一显式 3D 几何通道**：`LingBot-Map 2.0` 从视频流反演出的 3D 点云、`pose_map_c2w`、平滑碰撞风险与探索率 → 前端独立 3D 雷达/几何视口与闭环玩法反馈。

---

## 三、明确的“避坑指南”（低可行性反模式）

为避免在有限工期内浪费时间或产生视觉穿帮，团队达成共识**规避以下高风险路线**：
- **不做客户端 4× 神经插帧（如强行用 RIFE 把 16 FPS 插到 60 FPS）**：会强制叠加帧缓冲延迟、在快速转头时产生严重果冻伪影，且浏览器无法直接运行 CUDA 神经网络。背景纹理老老实实以原生 `16–20 FPS` 刷新，靠 60 Hz 前景、HUD、3D 点云视口与轻量重投影保证流畅度。
- **不依赖 NVIDIA DLSS（超分/插帧）**：DLSS 强依赖原生 DX12/Vulkan 引擎的逐像素 3D Motion Vectors、Depth Buffer 及 RTX 40/50 硬件，与纯 2D RGB 世界模型输出和跨平台 WebGL2 浏览器完全不兼容。
- **不在云端做 2× 神经超分（如 Real-ESRGAN）后再推流**：像素量扩大 4 倍会导致编码耗时与公网带宽暴涨（25+ Mbps）并引入帧间闪烁。
- **不在神经背景地面中放置世界系 3D 实体（如立在地上的 3D 敌人/宝箱）**：在无逐帧 Z-buffer 且存在 12.6% Action-Geometry Slip 的前提下，必然导致严重滑步与遮挡穿帮；前端 3D 模型应放在**相对相机位置受控的前景空间**，或放在**以 `LingBot-Map 2.0` 为坐标系的独立 3D 视口**中。

---

## 四、开放设计空间（以下仅作方向参考，具体方案由负责人与用户讨论决定）

为充分尊重成员创造力并避免过度限制，以下方向**均为可选参考，而非硬性要求**：

- **前端 CG 方向参考（由 Member B 结合用户意见自主选型）**：
  - *前景形式*：如第一人称机甲座舱（类似《泰坦陨落》风格，装甲窗框还可自然遮挡视点扭曲黑边并缩小有效背景视窗）、飞船驾驶舱、手持 3D 扫描仪/法杖或其他相机空间 3D 实体；
  - *光照与材质*：自定义 Blinn-Phong / PBR / 菲涅尔 GLSL Shader，可选结合神经背景实时白平衡/全局光色分析；
  - *背景延迟掩盖与透视对齐*：如 2D Homography 旋转时间扭曲（$H = K \Delta R K^{-1}$）、轻量纯 GLSL 空间超分/锐化（如 5-tap AMD FidelityFX CAS、Lanczos 等，普通轻薄本核显 `< 0.5 ms` 即可运行）、或其它适合当前美术风格的着色器；若需使前景透视与背景视角自然匹配，前端 Three.js 透视相机 `vFOV` 可选参考对齐 `~58.7°`（对应 16:9 下上游默认内参 `hFOV ≈ 90°`）；
  - *3D 几何视口*：利用 `map_update` 渲染嵌入式 3D 点云雷达、相机视锥体、历史轨迹或可切换放大的战术 3D 视图。
- **玩法与资产方向参考（由 Member C 结合用户意见自主设计）**：
  - *关卡首帧（严格 `16:9`，推荐 `832×464`）*：可用 Unity / UE / Blender 渲染（推荐标准无畸变针孔 `hFOV ≈ 90°`、`vFOV ≈ 58.3°–58.7°`、水平平视 `roll=0°, pitch≈0°`；若开启 `--enable-metric-depth-anchor` 并导出首帧真值深度还可辅助 `LingBot-Map 2.0` 做公制尺度标定），也可用符合上述水平透视规范的 AIGC 概念图（非 `16:9` 会被服务端直接拒绝）；
  - *闭环游戏机制*：可结合点云探索覆盖率、软碰撞护盾消耗、主动扫描 + 轻量 VLM/CLIP 判定、动态 Prompt 环境演变、以及 `R` 键 `< 1 s` 热重置自由设计完整胜负闭环。

---

## 五、后端（线 A）鲁棒性加固状态（2026-12-14 已落地）

以下后端加固项已于 2026-12-14 代码交付并通过全量单测（详情见 [`../../server/README.md`](../../server/README.md)）：
1. [x] **开局 `1.0 s` 确定性侧移校准 + 稳态 3 级 `persistent` 门控**：解决开局静止/纯旋转导致 `LingBot-Map 2.0` 前 8 帧无视差退化与 64 帧滑窗污染问题；
2. [x] **稳健尺度、真多帧体素与混合碰撞**：前缀 8 帧联合高置信度 `d_ref` 标定（含 top-20% 兜底 + 可选 `--enable-metric-depth-anchor`）+ `pose_map_c2w` 同尺度对齐 + 世界系去地面 360°/前向混合碰撞与 Attack-Release EMA；
3. [x] **画质、同步与容错增强**：默认 WebP 质量 `88`、`frame` 逐 latent 绑定 `pose_c2w` 与 `ack_event_id`、严格 16:9 `error` 返回、独立高优 `map_update` 通道、无客户端空闲 GPU 暂停；
4. [ ] **G4 实机阈值调优 & 可选 `vlm_judge.py`**：拉取最新 `main` 在 Colab G4 复测消融，并待团队敲定具体玩法闭环后按需接入 `game_state`。
