# `client/` — 本地 60 FPS CG 前端与 Shader 合成器

目标运行环境：本地笔记本（无需云端 GPU 凭据；日常开发连接 `scripts/mock_server.py`）。

## 计划模块
- `camera_se3` — 显式 $SE(3)$ 刚体相机物理（弹簧阻尼、冲刺 FOV、碰撞回弹、角速度限幅防漂移）
- `ring_buffer` — 异步 Producer–Consumer 环形缓冲队列与 Frame Pacer（16→60 Hz 解耦渲染）
- `shaders/` — 2D Homography 鼠标转头即时延迟掩盖、混合 3D 前景合成、自定义 GLSL 后处理（色差/暗角/扫描波/故障线）
- `hud/` — 3D 点云雷达小地图、碰撞告警、任务目标状态与**实时性能 Debug HUD**（FPS、chunk 延迟 ms、缓冲深度、输入叠加）

> 提醒：所有 CG 核心文件须包含清晰数学推导与坐标系约定注释，确保答辩可独立推导。
