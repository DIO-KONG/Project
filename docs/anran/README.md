# Member B — Anran 个人工作区文档

> 建议认领角色：**60 FPS CG 前端与 Shader 合成器**（技术栈已定：**WebGL2 + Three.js + Vite + TypeScript**；具体模块划分、3D 前景与 Shader 效果由负责人自行合理安排，只需遵守 `docs/protocol.md` 协议契约）。

## 1. 本地环境记录（请填写后同步简要条目到根目录 `AGENTS.md`）
- **操作系统**：Windows 11 + WSL2 (Ubuntu)
- **GPU / 浏览器**：NVIDIA GeForce RTX 5060 Laptop GPU / Microsoft Edge
- **前端与本地环境**：`./.venv`（Python 3.12，用于跑 Mock Server）+ `client/`（WebGL2 + Three.js + Vite + TypeScript，Node.js v24.22.2 / npm v11.19.1）

## 2. 离线开发工作流（无需 Colab 凭据）
1. 阅读通用指南：[`../guidance/00_INDEX.md`](../guidance/00_INDEX.md) 与 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
2. 核对通信协议：[`../protocol.md`](../protocol.md)。
3. 本地启动 Mock 推流服务器（0 算力消耗，模拟 16 FPS 神经帧 + 3D 雷达点云）：
   ```bash
   ./.venv/bin/python scripts/mock_server.py
   ```
4. 需要真实 Colab G4 联调时，微信联系 Wenhao 启动云端推理与转发。

## 3. 负责模块
1. SE(3) 相机控制（camera_se3）

2. 异步 Ring Buffer / Pacer

3. 延迟隐藏（Homography / 帧插值）

4. 60 FPS CG 前端（Three.js + WebGL2）

5. GLSL 后处理 Shader

6. 实时 HUD（FPS / Chunk 延迟 / Buffer 深度）

## 4. 个人开发与排障笔记
- （在此记录关键 Shader 推导、帧调度参数调优与待同步到 `AI_Usage_Log.md` 的事项）
1. 核心功能实现清单（对应作业 Rubric）
异步 Ring Buffer / Pacer：实现了基于 WebSocket + MessagePack 的流式解码，采用生产者-消费者队列，将后端 16 FPS 的数据平滑输出到 60 FPS 的渲染循环中。

混合 CG 渲染 (Hybrid CG Compositing)：使用正交相机渲染 2D 神经视频背景，透视相机渲染 3D 前景层，并通过 renderer.clearDepth() 实现深度隔离的 Alpha 叠加。

SE(3) 相机外参控制：利用键盘输入实时计算虚拟相机的 Camera-to-World 4x4 矩阵，以 10Hz 频率打包发送给后端。

客户端延迟隐藏 (Latency Masking)：结合 Pointer Lock 鼠标锁定，计算鼠标移动速度，将其映射为背景纹理的 UV 偏移（模拟 Homography 视角变换），并加入了平滑阻尼和自动回正，欺骗视觉掩盖生成延迟。

自定义 GLSL 后处理：编写了 Fragment Shader，实现了基于屏幕距离的暗角（Vignette）和 RGB 色差（Chromatic Aberration）效果，用于低血量受击反馈。

3D 点云雷达：解析后端发来的二进制点云坐标与 RGB 数据，使用 Scissor 测试在左下角渲染画中画 3D 雷达，并包含碰撞预警背景闪烁。

2. 临时演示代码（后续联调可随时替换或删除）
在当前的 Mock 测试中，为了证明前端 CG 渲染管线与 Shader 管线是通的，添加了以下演示性质的代码：

3D 第一人称法杖：使用 Three.js 几何体拼装的临时前景道具，用于验证“3D 前景 + AI 视频背景”的混合渲染能力。后期可无缝替换为真实枪械或载具。

H 键扣血 / R 键回血：用于触发 GLSL 受击 Shader 的测试按键。等待真实碰撞/受击逻辑接入后即可移除。

雷达扫描线：为了掩盖后端 Mock 数据点云乱飞的问题而加上的视觉装饰，不影响底层点云解析逻辑。

3. 待同步到 AI_Usage_Log.md 的事项
使用了 AI 助手辅助编写了 Three.js 的双相机渲染循环、WebGLRenderTarget 的后处理管线绑定，以及正确的 MsgPack 二进制数据流内存解析方式（修正了 Uint8Array 到 Float32Array 的 byteOffset 偏移错误）。

手动解决了 WSL 跨 Windows 文件系统导致的 Vite HMR 热更新失效问题。

手动推导了相机坐标系的 SE(3) 旋转矩阵与纹理 UV 偏移的映射关系。
