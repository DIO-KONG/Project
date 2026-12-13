# `server/` — 云端世界模型推理与 3D 感知后端

目标运行环境：Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`），亦支持本地 `--backend dry` CPU 联调。

## 已实现模块（Phase 1 + Phase 3 3D 重建）
- `control.py` — 线程安全双模相机控制器 `StreamingControl`（`camera_actions` 按键/鼠标积分 + 显式 `se3_pose` 转换至 OpenCV 帧间相对位姿、45°/s 防漂移限幅、热切换/重置触发）。
- `world_engine.py` — 常驻 `WorldEngine`（单次加载并编译 `lingbot-world-v2-realtime`，`rollout_gen_id` 防跨 rollout 在途帧泄漏、`< 1 s` 热重置与基于末帧锚点的动态 Prompt 无缝切换、WebP `method=0` 异步编码、`~6.3 ms/帧`、真实 VRAM 遥测与关键帧/重置回调挂载点）。
- `recon_3d.py` — 旁路流式 3D 重建引擎 `StreamingRecon3D`（耦合 **`LingBot-Map 2.0`**，基于 8 帧前缀自动尺度校准、置信度天然去天空、动态体素命中投票 `hits>=2`、前方安全锥碰撞距离与探索覆盖率，支持 `--recon-backend {none,dry,lingbot_map2}`）。
- `ws_server.py` — 实现 [`docs/protocol.md`](../docs/protocol.md) v0.2 的双流 WebSocket + MessagePack 服务端（同步推送 `frame` 与 `map_update`、单活跃会话非阻塞替换、Drop-oldest 背压保护）。

## 计划扩展与鲁棒性加固（下一独立代码 PR）
- `world_engine.py` / `recon_3d.py` 鲁棒性加固：运动门控关键帧筛选 + 开局 1 秒进场微运镜（修复开局静止/纯旋转导致 8 帧无视差退化）、前缀 8 帧联合高置信度 `d_ref` 标定、可选消费 `init.first_depth_m` 做绝对米制尺度标定、`collision_risk` 时序平滑、默认 WebP 质量 `85–88`、`frame.ack_event_id` 回显。
- `vlm_judge.py` — 轻量 VLM/CLIP 裁判与动态事件 Prompt 导演（待团队敲定具体闭环玩法后接入 `game_state`）。

## 运行方式
- **本地 CPU 冒烟测试**：
  ```bash
  ./.venv/bin/python -m server.ws_server --backend dry --port 30000
  ./.venv/bin/python scripts/test_ws_client.py --frames 48 --test-reset
  ```
- **Colab G4 真机启动（Wenhao 专属，全部走 `colab exec`，占 0 SSH 槽位）**：
  ```bash
  ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/run_server.py
  set -a && source .env && set +a
  ./.venv/bin/colab exec -s csc4140-g4 --env "CF_TUNNEL_TOKEN=$CF_TUNNEL_TOKEN" -f scripts/colab/start_tunnel.py
  ./.venv/bin/python scripts/test_ws_client.py --url wss://colab.diokong.com/v1/realtime_video/generate --frames 160 --test-reset --out benchmarks/g4_diokong_dual_stream_e2e.json
  ```
  > 注：`./scripts/tunnel_g4.sh`（`colab ssh -L`）受 Jupyter 中继限速（~0.38 Mbps），仅保留用于管理/调试，实时推流一律使用 `scripts/colab/start_tunnel.py`。
