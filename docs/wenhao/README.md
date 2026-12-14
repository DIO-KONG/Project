# Wenhao — 个人工作区文档

- **角色**：世界模型推理后端、3D 几何重建（`LingBot-Map` / 点云碰撞）、云端算力编排与 Profiling。
- **凭据归属**：Google One Ultra (Colab CLI)、Google Drive 权重仓、Hugging Face Token、远程 RTX 5080 服务器访问均归属 Wenhao。其他成员如需云端算力联调或凭据协助，请通过微信联系 Wenhao。

## 目录索引

| 文件 | 说明 |
| :--- | :--- |
| [`01_COLAB_ENVIRONMENT_SETUP.md`](./01_COLAB_ENVIRONMENT_SETUP.md) | Debian 13 + Miniconda `.venv` + Colab CLI + SSH `ed25519` 隧道 + Google Drive 权重仓 + G4/5080 环境手册 |
| [`02_COMPUTE_ACCESSIBILITY_TESTS.md`](./02_COMPUTE_ACCESSIBILITY_TESTS.md) | Phase 0 六步计算资源部署可及性试验（Test 0 ~ Test 5） |
| [`03_ARCHITECTURE_AND_ORAL_DEFENSE_NOTES.md`](./03_ARCHITECTURE_AND_ORAL_DEFENSE_NOTES.md) | **架构心智模型与 Oral Defense 技术答辩速查**（模型推理链路、CG 范式归类、高频 Q&A） |
| [`04_GENERATIVE_WORLD_3D_RECON_EXPLORATION.md`](./04_GENERATIVE_WORLD_3D_RECON_EXPLORATION.md) | **生成式世界模型下的 3D 点云重建探究指南**（对比仿真/真实相机、Action-Geometry Slip、`LingBot-Map 2.0` 选型与 `server/recon_3d.py` 蓝图） |
| [`05_NEXT_STEPS_TODO.md`](./05_NEXT_STEPS_TODO.md) | **Wenhao 非阻塞开发与调优待办清单**（P0 运维自愈/诊断台/G4 消融、P1 团队提速器、P2 加分项与执行顺序） |

## 关键脚本入口
- `scripts/colab/probe_hardware.py` — 探测 Colab GPU 型号、`sm_120` 算力与显存
- `scripts/colab/acquire_g4.py` — 低频礼貌重试申请 G4（防 503 暴击、带桌面通知与次数上限）
- `scripts/colab/download_weights.py` — 用廉价 CPU VM 下载 ~15 GB 必需权重与预编译轮子至 Drive
- `scripts/colab/verify_drive_weights.py` — 校验 Drive 权重与轮子完整性
- `scripts/colab/bootstrap_g4.sh` — 7 步一键冷启脚本：安装 `LingBot-World 2.0` + `LingBot-Map 2.0`（`--no-deps` 保 PyTorch `2.8.0+cu128`）、同步 Drive→NVMe 权重/编译缓存、克隆/更新 `csc4140-project` 并预装 `cloudflared`（通过 `colab ssh -s csc4140-g4 -i ~/.ssh/colab` 运行）
- `scripts/colab/run_server.py` — 通过 `colab exec` 在 G4 后台启动 `server/ws_server.py`（占 0 SSH 槽位；支持环境变量透传 `USE_RAW_FIRST_FRAME` / `DISABLE_INTRO_SWEEP` / `ENABLE_METRIC_DEPTH_ANCHOR` / `NO_PAUSE_WHEN_IDLE` / `WS_QUALITY` 等并自动探测 `/health`）
- `scripts/colab/start_tunnel.py` — 通过 `colab exec` 在 G4 启动 `cloudflared` 边缘隧道（支持 Named Tunnel `wss://colab.diokong.com/v1/realtime_video/generate` 与 Quick Tunnel 回退）
- `scripts/tunnel_g4.sh` — 本地一键启动 Colab G4 SSH 端口转发隧道（仅限管理/调试，实时推流请用 `start_tunnel.py`）
- `scripts/test_ws_client.py` — 剧本化 WebSocket 压测与诊断台（支持 `--scenario`、`--first-frame`/`--first-depth`、`--export-dir` 一键导出 `.mp4`/`.ply`/CSV/JSON 及 `C414REC1` `.msgpack` 录包）
- `scripts/mock_server.py` — 离线协议 Mock 与 `--replay <recording.msgpack>` 真机回放服务器（同端口支持 `/health`）
