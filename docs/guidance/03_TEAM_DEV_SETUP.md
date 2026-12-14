# 全员通用本地开发环境搭建指南

> 本文档面向团队**所有成员**（Windows / macOS / Linux 均可），用于搭建本地工作区虚拟环境、运行离线 Mock 推流服务器、以及开展 60 FPS 前端/玩法/资产开发。  
> Wenhao 的云端 Colab CLI / Google Drive / G4 / 5080 专属配置已独立存放于 [`../wenhao/01_COLAB_ENVIRONMENT_SETUP.md`](../wenhao/01_COLAB_ENVIRONMENT_SETUP.md)。

---

## Step 1：克隆仓库与个人目录认领

```bash
git clone <仓库地址>
cd Project
```

首次加入仓库后请完成两件小事：
1. 将 `docs/member_b/` 或 `docs/member_c/` 重命名为你的名字/英文 ID，并在其中记录本机环境与负责模块。
2. 在根目录 `AGENTS.md` 对应的 `### Team Member:` 小节填好简短条目（5–10 行）。

---

## Step 2：创建工作区局部虚拟环境（Python 3.12）

所有成员统一在仓库根目录创建 `./.venv`（已在 `.gitignore` 中忽略，不会进入 Git）：

- **使用 Conda / Miniconda**：
  ```bash
  conda create -p ./.venv python=3.12 -y
  conda activate ./.venv
  ```
- **或使用 `uv` / 标准 `venv`（推荐，轻量快速）**：
  ```bash
  uv venv --python 3.12 .venv          # 或 python3.12 -m venv .venv
  source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
  ```

安装本地通用依赖（不含重型 CUDA/模型训练库，普通笔记本数秒装完）：
```bash
pip install --upgrade pip
pip install -r requirements-local.txt
```

---

## Step 3：前端渲染栈准备（已选定：WebGL2 + Three.js + Vite + TypeScript）

前端位于 `client/` 目录，统一采用 **WebGL2 + Three.js + Vite + TypeScript**（跨 Windows / macOS / Linux 浏览器零驱动即开即玩）：
- 安装 **Node.js >= 20 LTS** 与 `npm`；
- 进入 `client/` 后执行 `npm install`（核心依赖 `three`、`@msgpack/msgpack`、`vite`、`typescript`）与 `npm run dev` 启动 60 FPS 本地前端；
- 浏览器连接地址（遵循 [`../protocol.md`](../protocol.md) v0.2）：
  - **离线开发（0 CU）**：`ws://127.0.0.1:30000/v1/realtime_video/generate`（连 `scripts/mock_server.py`）；
  - **云端真机联调**：`wss://colab.diokong.com/v1/realtime_video/generate`（由 Wenhao 启动 Colab G4 + Cloudflare Named Tunnel）。

---

## Step 4：启动本地 Mock Server 离线联调（0 云端成本）

在不连接 Colab G4 的情况下，本地可直接启动协议兼容的模拟推流器：

- **合成渲染模式**（无需任何录包，随时可用）：
  ```bash
  ./.venv/bin/python scripts/mock_server.py --port 30000 --fps 16
  ```
- **真机录包离线回放模式**（强烈推荐！向 Wenhao 获取 G4 实录的 `recording.msgpack` 后即可零 CU 成本回放真实 `832×464` 背景帧与真实 `LingBot-Map 2.0` 点云/碰撞遥测）：
  ```bash
  ./.venv/bin/python scripts/mock_server.py --replay recordings/g4_v2_default/recording.msgpack --port 30000 --fps 16
  # 可选：--replay-pacing recorded 按原始帧间时间戳回放；--no-loop 播完一遍即停
  ```

启动后可先用 `GET /health` 1 秒确认服务与模式（本地 `http://127.0.0.1:30000/health`，云端真机 `https://colab.diokong.com/health`），再在本地连接 `ws://127.0.0.1:30000/v1/realtime_video/generate`，验证：
- MessagePack 二进制帧接收与异步 Ring Buffer；
- 键盘/鼠标 `camera_actions` / `se3_pose` 控制回环；
- 模拟/真实 3D 雷达点云、碰撞距离告警与 `game_state` 闭环 HUD。

---

## Step 5：需要真实模型联调时

当你需要用真实 `LingBot-World 2.0 (1.3B)` 验证自定义 `first_frame`、动态 Prompt 效果或 3D 重建画面时，直接通过微信联系 Wenhao 开启云端 G4 会话及 Cloudflare 隧道（`wss://colab.diokong.com/v1/realtime_video/generate`），切勿尝试在无凭据情况下运行 `scripts/colab/` 中的脚本。
