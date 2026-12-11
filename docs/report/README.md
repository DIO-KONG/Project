# SIGGRAPH 风格技术报告工作区（4–6 页 PDF）

> 最终必交物之一：4–6 页 SIGGRAPH 风格技术报告 PDF。

## 必备章节规划
1. **Introduction & Motivation** — 从经典光栅化到实时交互式神经世界模型，以及本项目在纯像素预测之外引入的 CG 与 3D 几何闭环。
2. **System Architecture** — Pathway A+B 混合流式架构、异步 Producer–Consumer 缓冲与隧道拓扑图。
3. **Computer Graphics Integration** — 显式 $SE(3)$ 相机运动学、2D Homography 延迟掩盖、混合 3D 前景合成与自定义 GLSL 后处理 Shader、`LingBot-Map` 实时 3D 点云重建与碰撞雷达。
4. **Closed-Loop Gameplay Design** — 目标、交互反馈、VLM/CLIP 裁判与动态 Prompt 导演状态机。
5. **Quantitative Profiling & Ablation** — **严格使用 `benchmarks/` 中的真实测量数据**（TTFF 首块延迟、稳态 FPS、峰值 VRAM、带宽/RTT、消融对比表）。
6. **Failure-Case Analysis & Mitigations** — 例如快速旋转视角导致的空间漂移、长时程一致性退化及角速度限幅/重投影缓解方案。
