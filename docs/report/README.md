# SIGGRAPH 风格技术报告工作区（4–6 页 PDF）

> 最终必交物之一：4–6 页 SIGGRAPH 风格技术报告 PDF（具体章节组织与叙述风格由负责成员结合团队最终实现自主调整）。

## 必备章节规划（方向参考）
1. **Introduction & Motivation** — 从经典光栅化到实时交互式神经世界模型，阐明生成式背景缺乏显式 3D 几何/Z-buffer 的现实约束，以及本系统围绕其构建的混合渲染与 3D 重建闭环。
2. **System Architecture** — Pathway A+B 云边混合流式架构（Colab G4 + Cloudflare Named Tunnel `wss://colab.diokong.com`）、异步 Producer–Consumer 缓冲与前后端解耦协议（`docs/protocol.md` v0.2）。
3. **Computer Graphics Integration** — 围绕实际落地的 CG 核心模块展开数学推导与实现细节：
   - 显式 $SE(3)$ 相机控制与坐标系转换；
   - 相机空间 3D 光栅化前景（如座舱/手持设备）与自定义光照着色（含实时帧光色耦合思路）；
   - 背景画布的 2D 视点重投影/延迟掩盖与轻量 GLSL 空间清晰化（如默认 Bilinear vs. 空间超分对比）；
   - `LingBot-Map 2.0` 实时 3D 点云重建、体素投票与独立 3D 几何视口渲染。
4. **Closed-Loop Gameplay Design** — 目标、探索率与容错软碰撞交互反馈、VLM/动态 Prompt 演变与 `< 1 s` 热重置闭环。
5. **Quantitative Profiling & Ablation** — **严格使用 `benchmarks/` 中的真实测量数据**：
   - TTFF 首块延迟、稳态 FPS、峰值 VRAM、带宽对比（`colab ssh 0.38 Mbps` vs. `cloudflared 6.77 Mbps`）；
   - `LingBot-Map 2.0` 同卡共生开销（`~96.8 ms/帧`、`+10.47 GB VRAM`、多视角体素共识 `83.9%`）；
   - 前端清晰化/WebP 质量/运动门控初始化等真实消融表。
6. **Failure-Case Analysis & Design Rationale** — 基于实测 **`12.6%` Action-Geometry Slip**、原生 `832×464` 分辨率、开局静止零基线退化与快速转头漂移，严谨论证系统架构取舍（为何不在背景地面摆世界系 3D 物体、为何不做 4× RIFE/DLSS、以及对应的工程缓解方案）。
