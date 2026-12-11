# `server/` — 云端世界模型推理与 3D 感知后端

目标运行环境：Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`）。

## 计划模块
- `world_engine.py` — 封装 `kaarelkaarelson/lingbot-world-v2-realtime` (`LiveSource` + `pose_provider` + 动态 T5 Prompt 热更新)
- `recon_3d.py` — 耦合 `LingBot-Map`（或轻量流式深度/点云）输出实时点云、探索覆盖率与障碍距离
- `vlm_judge.py` — 轻量 VLM/CLIP 裁判与动态事件 Prompt 导演
- `ws_server.py` — 实现 [`docs/protocol.md`](../docs/protocol.md) 的 WebSocket + MessagePack 推流服务
