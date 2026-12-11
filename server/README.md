# `server/` — 云端世界模型推理与 3D 感知后端

目标运行环境：Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`），亦支持本地 `--backend dry` CPU 联调。

## 已实现模块（Phase 1）
- `control.py` — 线程安全双模相机控制器 `StreamingControl`（`camera_actions` 按键/鼠标积分 + 显式 `se3_pose` 转换至 OpenCV 帧间相对位姿、45°/s 防漂移限幅、热切换/重置触发）。
- `world_engine.py` — 常驻 `WorldEngine`（单次加载并编译 `lingbot-world-v2-realtime`，支持 `< 2 s` 热重置与基于末帧锚点的动态 Prompt 无缝切换、异步 WebP 编码线程池、真实 VRAM 遥测与 Phase 3 3D 回调挂载点）。
- `ws_server.py` — 完整实现 [`docs/protocol.md`](../docs/protocol.md) v0.1 的 WebSocket + MessagePack 服务端（单活跃会话隔离、Drop-oldest 背压保护）。

## 计划扩展模块（Phase 3）
- `recon_3d.py` — 挂载到 `WorldEngine.register_3d_callback`，耦合 `LingBot-Map` 输出实时 3D 点云、探索率与碰撞距离（`map_update`）。
- `vlm_judge.py` — 轻量 VLM/CLIP 裁判与动态事件 Prompt 导演（`game_state`）。

## 运行方式
- **本地 CPU 冒烟测试**：
  ```bash
  ./.venv/bin/python -m server.ws_server --backend dry --port 30000
  ./.venv/bin/python scripts/test_ws_client.py --frames 48 --test-reset
  ```
- **Colab G4 真机启动（Wenhao 专属，不占 SSH 槽位）**：
  ```bash
  ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/run_server.py
  ./scripts/tunnel_g4.sh csc4140-g4 30000
  ./.venv/bin/python scripts/test_ws_client.py --frames 120 --test-reset --out benchmarks/g4_ws_e2e.json
  ```
