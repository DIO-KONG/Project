# Wenhao — 个人工作区文档

- **角色**：世界模型推理后端、3D 几何重建（`LingBot-Map` / 点云碰撞）、云端算力编排与 Profiling。
- **凭据归属**：Google One Ultra (Colab CLI)、Google Drive 权重仓、Hugging Face Token、远程 RTX 5080 服务器访问均归属 Wenhao。其他成员如需云端算力联调或凭据协助，请通过微信联系 Wenhao。

## 目录索引

| 文件 | 说明 |
| :--- | :--- |
| [`01_COLAB_ENVIRONMENT_SETUP.md`](./01_COLAB_ENVIRONMENT_SETUP.md) | Debian 13 + Miniconda `.venv` + Colab CLI + SSH `ed25519` 隧道 + Google Drive 权重仓 + G4/5080 环境手册 |
| [`02_COMPUTE_ACCESSIBILITY_TESTS.md`](./02_COMPUTE_ACCESSIBILITY_TESTS.md) | Phase 0 六步计算资源部署可及性试验（Test 0 ~ Test 5） |

## 关键脚本入口
- `scripts/colab/probe_hardware.py` — 探测 Colab GPU 型号、`sm_120` 算力与显存
- `scripts/colab/acquire_g4.py` — 低频礼貌重试申请 G4（防 503 暴击、带桌面通知与次数上限）
- `scripts/colab/download_weights.py` — 用廉价 CPU VM 下载 ~15 GB 必需权重与预编译轮子至 Drive
- `scripts/colab/verify_drive_weights.py` — 校验 Drive 权重与轮子完整性
- `scripts/colab/bootstrap_g4.sh` — G4 开机环境初始化与 Drive → NVMe 权重/缓存同步
- `scripts/tunnel_g4.sh` — 本地一键启动 Colab G4 SSH 端口转发隧道（默认 `:30000`）
