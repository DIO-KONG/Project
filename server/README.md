# `server/` — 云端世界模型推理与 3D 感知后端

目标运行环境：Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`），亦支持本地 `--backend dry` CPU 联调。

## 已实现模块（Phase 1 + Phase 3 3D 重建 + 2026-12-14 工程加固）
- `control.py` — 线程安全双模相机控制器 `StreamingControl`（`camera_actions` 按键/鼠标积分 + 显式 `se3_pose` 转换至 OpenCV 帧间相对位姿、SVD $SO(3)$ 正交化与 Rodrigues `≤45°/s` 防漂移限幅、开局 `1.0 s` 确定性侧移+前移校准微运镜并零顿挫交还控制、`dynamic_prompt` 位姿连续性保持、逐 chunk `(latent_c2ws, ack_event_id)` 同步快照）。
- `world_engine.py` — 常驻 `WorldEngine`（单次加载并编译 `lingbot-world-v2-realtime`、严格 `16:9` / `832×464` 首帧强校验、精确 rollout 索引 `{0,2,...,14}` 8 帧前缀抽样与 `--use-raw-first-frame` A/B 开关、逐 latent 绑定 `pose_c2w` 与 `ack_event_id`、`rollout_gen_id` 防跨 rollout 在途帧泄漏、`< 1 s` 热重置与基于末帧锚点的动态 Prompt 无缝切换、默认 WebP `quality=88` 异步编码、预热后无客户端自动暂停 GPU 的 `pause_when_idle` 机制）。
- `recon_3d.py` — 旁路流式 3D 重建引擎 `StreamingRecon3D`（耦合 **`LingBot-Map 2.0`**，前缀 8 帧 RGB 缓冲 + 联合高置信度 `d_ref` 标定与可选 `--enable-metric-depth-anchor` 绝对米制标定、与 `points_xyz` 同尺度缩放的 `pose_map_c2w[:3, 3]`、稳态 3 级 `persistent` 门控 `persist/query/skip`、向量化真多帧体素投票 `view_hits` 每帧至多 `+1`、近景优先 + 全局均匀 `snapshot()` 下采样、世界系垂直躯干带去地面 + 前向安全锥/360° 周向包络 + 2 帧防抖近距贴墙消歧 + Attack-Release EMA 平滑的混合碰撞引擎）。
- `ws_server.py` — 实现 [`docs/protocol.md`](../docs/protocol.md) v0.2 的双流 WebSocket + MessagePack 服务端（对非法首帧/深度返回 `type == "error"` 而不卡死客户端、独立非抢占高优 `map_q` 防 `map_update` 被视频突发流挤丢、畸形/NaN 事件容错不掉线、新增 `--disable-intro-sweep`、`--use-raw-first-frame`、`--enable-metric-depth-anchor`、`--no-pause-when-idle` 与默认 `--quality 88` 等 CLI 开关）。

## 待办与后续联调项
- **Colab G4 实机重测与参数调优**：拉取最新 `main` 在 G4 跑通双流 E2E、执行 `use_raw_first_frame=False vs True` A/B 消融与阈值微调，落盘 `benchmarks/`。
- `vlm_judge.py`（可选）— 轻量 VLM/CLIP 裁判与动态事件 Prompt 导演（待团队敲定具体闭环玩法后按需接入 `game_state`）。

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
