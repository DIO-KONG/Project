# Wenhao 专属环境搭建手册（Debian 13 + Colab CLI + G4 + 5080）

> 本手册仅面向 **Wenhao**（持有 Google One Ultra / Colab / Hugging Face 凭据）。其余成员的本地通用环境搭建请见 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
>
> **当前已就绪状态（2026-12-11 核验）**：
> - **本地机器**：Debian GNU/Linux 13 (trixie)，`RTX 4070 Laptop GPU (8188 MiB)`，31 GiB RAM，687 GB 可用磁盘，`~/miniconda3/bin/conda` (26.9.4，未入全局 PATH)。
> - **工作区虚拟环境**：`./.venv`（Python 3.12.16）**已创建**，`./.venv/bin/colab` **已登录**（实测 `1000.00 compute units`，0 活跃会话）。
> - **Colab SSH 密钥**：**已生成** `/home/wenhao/.ssh/colab`（公钥 `/home/wenhao/.ssh/colab.pub`）。
> - **云端主力**：Colab CLI 调度 `G4`（`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`, 48C/176G RAM）。
> - **云端权重仓**：Google Drive `/MyDrive/Colab/CSC4140/`。
> - **辅助服务器**：远程 `RTX 5080 (16 GB)` 服务器。

---

## Step 1：本地 Debian 13 工作区虚拟环境（Miniconda 局部 `.venv`）

按照你的习惯，**不把 Miniconda 写入 `~/.bashrc` 全局 PATH**，而是用绝对路径在当前项目目录创建 Python 3.12 的局部虚拟环境 `./.venv`（选择 **3.12** 是为了与 `lingbot-world-v2-realtime` 的 `cp312` 生态保持一致）：

```bash
cd /home/wenhao/Workspace/CSC4140/Project

# 1. 创建工作区局部虚拟环境 (Python 3.12)
~/miniconda3/bin/conda create -p ./.venv python=3.12 -y

# 2. 激活方式（以后每次新开终端进入项目目录执行即可，不污染全局环境）
eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate /home/wenhao/Workspace/CSC4140/Project/.venv

# 验证路径（确认指向工作区 .venv）
which python && python --version
```

安装本地核心控制与前端通信工具链（无需在 4070 上装重型 `flash-attn`）：

```bash
pip install --upgrade pip
pip install \
  google-colab-cli \
  msgspec \
  websockets \
  websocket-client \
  numpy \
  opencv-python \
  pillow \
  pyyaml \
  pytest
```

> **如果本地客户端选择 Python 渲染栈（ModernGL / Pygame / PyOpenGL）**：可追加 `pip install moderngl pygame-ce pyglm`。  
> **如果本地客户端选择 Web 渲染栈（Three.js + Vite + GLSL，推荐！跨平台，两位队友无论 Mac/Win/Linux 零配置即开即玩）**：你本机已有 `/usr/bin/node` 和 `/usr/bin/npm`，后续在 `client/` 执行 `npm create vite@latest` + `npm install three @msgpack/msgpack` 即可，前端浏览器原生 60 FPS WebGL2 + GLSL 体验极佳且极其适合录制演示视频！

---

## Step 2：配置 `google-colab-cli` 认证与 SSH 密钥

### 2.1 CLI 认证（OAuth2 vs ADC）

`google-colab-cli` 支持两种认证模式：

- **方式 A：默认 OAuth2（个人交互推荐，最简单）**
  首次运行任意查询命令会弹出或打印 Google 登录链接，授权后 Token 自动存入 Debian 系统 Keyring：
  ```bash
  colab usage
  colab whoami
  ```
  > **Debian 13 / KDE Keyring 踩坑提醒**：你的系统装有 KDE (`kwallet`/`SecretService`)。如果遇到 `Keyring locked` 警告导致在无图形终端/SSH 中卡住，解锁钱包即可，或切换到下面的方式 B（ADC）。

- **方式 B：Application Default Credentials（`--auth=adc`，AI Agent 自动化最稳）**
  如果你希望 Pi 中的 Agent 无阻塞调用 Colab CLI，安装 `gcloud` 后一次性签发带全套 4 个 scope 的 ADC 凭据：
  ```bash
  gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

  # 验证（注意 --auth=adc 必须放在子命令之前）
  colab --auth=adc whoami
  colab --auth=adc usage
  ```
  > **注意**：`colab auth` 是向云端 VM 注入 GCP 凭据的命令，**不能**修复本地 CLI 的 401/403 报错；遇到 CLI 鉴权问题一律用 `colab whoami` 检查当前账号与 scope。

### 2.2 准备 Hugging Face Token
`robbyant/lingbot-world-v2-1.3b-causal-fast` 和 `14b-causal-fast` 的下载需要 Hugging Face Read Token：
1. 在 [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 生成一个 **Read** 权限 Token（`hf_...`）。
2. 在项目根目录新建 `.env`（确保已在 `.gitignore` 中忽略）：
   ```bash
   echo 'HF_TOKEN=hf_你的实际Token' > .env
   chmod 600 .env
   ```

### 2.3 Colab SSH 专用 `ed25519` 密钥与隧道配置

`google-colab-cli` 服务端**强制拒绝 RSA 密钥**，只接受 `ed25519` 或 `ecdsa`（默认自动扫描 `~/.ssh/id_ed25519.pub`；因你已重命名为 `~/.ssh/colab`，调用 `colab ssh` 时需显式传 `-i ~/.ssh/colab`）。

- **已生成密钥路径**：
  - 私钥：`~/.ssh/colab`（`/home/wenhao/.ssh/colab`）
  - 公钥：`~/.ssh/colab.pub`（`/home/wenhao/.ssh/colab.pub`）

建立 G4 端口转发有两种方式：
- **方式一（推荐，零修改 `~/.ssh/config`）**：直接运行仓库内置脚本 [`../../scripts/tunnel_g4.sh`](../../scripts/tunnel_g4.sh)：
  ```bash
  ./scripts/tunnel_g4.sh              # 默认映射 30000:127.0.0.1:30000，会话 csc4140-g4
  ./scripts/tunnel_g4.sh csc4140-g4 30000
  ```
- **方式二（可选，用于 VS Code Remote-SSH 直连）**：在 `~/.ssh/config` 末尾追加：

```sshconfig
Host colab-g4
  ProxyCommand /home/wenhao/Workspace/CSC4140/Project/.venv/bin/colab ssh --proxy-mode -s csc4140-g4 --gpu G4
  User root
  IdentityFile ~/.ssh/colab
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  ServerAliveInterval 30
  ServerAliveCountMax 6
```

配置后可运行 `ssh -N -L 30000:127.0.0.1:30000 colab-g4`，把 Colab G4 上的 `ws://127.0.0.1:30000` 加密稳定地映射到本地 `ws://127.0.0.1:30000`（延迟极低、不暴露公网端口、支持 VS Code Remote-SSH 直连调试）。

---

## Step 3：Google Drive 权重持久化仓搭建（省 125× 积分策略）

### 目标目录结构（Google Drive）
```text
/content/drive/MyDrive/Colab/CSC4140/
├── weights/
│   ├── lingbot-world-v2-1.3b-causal-fast/     # 1.3B DiT 主权重 (~2.8 GB)
│   ├── lingbot-world-v2-14b-causal-fast/      # 仅 7 个共享文件: VAE + T5 + Tokenizer (~12 GB)
│   └── lingbot-map/                           # (可选 Bonus) lingbot-map.pt + skyseg.onnx
├── wheels/                                    # 预编译 sm_120 轮子 (sageattention 2.2.0 + flash_attn 2.8.3)
└── cache/
    └── inductor_cache_g4/                     # torch.compile 编译缓存（开机回填，2.5min → 35s）
```

### 核心省钱操作流程（用默认 CPU VM 下载，仅 `0.08 CU/hr`！）

```bash
# 1. 申请一台廉价 CPU VM（不要加 --gpu！）
colab new -s csc4140-dl

# 2. 【必须人工在本地终端执行】挂载你的 Google Drive 到 /content/drive
#    命令会打开浏览器授权页面，确认选择与 colab whoami 相同的 Google 账号
colab drivemount -s csc4140-dl

# 3. 执行精准下载脚本（把下面脚本保存为 scripts/colab/download_weights.py 后运行）
source .env
colab exec -s csc4140-dl --env HF_TOKEN="$HF_TOKEN" -f scripts/colab/download_weights.py

# 4. 下载完成立即关机释放资源！
colab stop -s csc4140-dl
```

**推荐的 `scripts/colab/download_weights.py` 核心逻辑**（只下载必需 ~15 GB，避免拉取完整 14B 权重）：

```python
import os
import subprocess
import urllib.request
from pathlib import Path

BASE = Path("/content/drive/MyDrive/Colab/CSC4140")
WEIGHTS = BASE / "weights"
WHEELS = BASE / "wheels"
(BASE / "cache").mkdir(parents=True, exist_ok=True)
WEIGHTS.mkdir(parents=True, exist_ok=True)
WHEELS.mkdir(parents=True, exist_ok=True)

token = os.environ.get("HF_TOKEN")
assert token, "HF_TOKEN not set! Pass via: colab exec --env HF_TOKEN=..."

# 确保最新版 huggingface_hub（提供 hf / huggingface-cli）
subprocess.run(["pip", "install", "-q", "-U", "huggingface_hub[cli]"], check=True)
from huggingface_hub import snapshot_download, hf_hub_download

print("[1/3] Downloading 1.3B causal-fast DiT weights...")
snapshot_download(
    repo_id="robbyant/lingbot-world-v2-1.3b-causal-fast",
    local_dir=str(WEIGHTS / "lingbot-world-v2-1.3b-causal-fast"),
    token=token,
)

print("[2/3] Downloading ONLY shared T5 / Wan2.1 VAE / Tokenizer from 14B repo...")
shared_files = [
    "Wan2.1_VAE.pth",
    "config.json",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "google/umt5-xxl/tokenizer.json",
    "google/umt5-xxl/tokenizer_config.json",
    "google/umt5-xxl/special_tokens_map.json",
    "google/umt5-xxl/spiece.model",
]
for fname in shared_files:
    hf_hub_download(
        repo_id="robbyant/lingbot-world-v2-14b-causal-fast",
        filename=fname,
        local_dir=str(WEIGHTS / "lingbot-world-v2-14b-causal-fast"),
        token=token,
    )

print("[3/3] Caching prebuilt sm_120 wheels (for RTX PRO 6000 / 5090, cp312, torch 2.8)...")
rel = "https://github.com/kaarelkaarelson/lingbot-world-v2-realtime/releases/download/v0.1.0"
for whl in [
    "sageattention-2.2.0-cp312-cp312-linux_x86_64.whl",
    "flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl",
]:
    dst = WHEELS / whl
    if not dst.exists():
        print(f"  Fetching {whl}...")
        urllib.request.urlretrieve(f"{rel}/{whl}", dst)

print("ALL ASSETS READY IN:", BASE)
```

> **Bonus 模型（可选，Day 4–5 再下也不迟）**：在同脚本追加下载 `robbyant/lingbot-map`（`lingbot-map.pt`）到 `WEIGHTS / "lingbot-map"` 即可。

---

## Step 4：Colab G4 (`RTX PRO 6000`, 96 GB) 推理环境冷启动加速方案

Colab VM 每次重建都会清空 `/content`，但利用 Drive 预存的权重 + 预编译 `sm_120` 轮子 + `.inductor_cache`，可以将每次开机准备时间压缩到 **2–3 分钟内**：

### G4 开机标准流程
```bash
# 1. 分配 G4 会话
colab new -s csc4140-g4 --gpu G4

# 2. 【人工执行一次】挂载 Google Drive
colab drivemount -s csc4140-g4

# 3. 远程安装与同步（建议封装为 scripts/colab/bootstrap_g4.sh 通过 colab ssh 执行）
```

**G4 端初始化关键命令（注意两点：Python 3.12 + Drive→NVMe 拷贝）**：
```bash
set -euo pipefail
DRIVE_BASE="/content/drive/MyDrive/Colab/CSC4140"
WORKDIR="/content/lingbot-world-v2-realtime"

# 1. 克隆 Pathway A 高速引擎
[ -d "$WORKDIR" ] || git clone https://github.com/kaarelkaarelson/lingbot-world-v2-realtime.git "$WORKDIR"
cd "$WORKDIR"

# 2. 确保 Python 3.12 环境（若 Colab 默认不是 3.12，用 uv 极速拉取独立 3.12，仅 ~15 秒）
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate

# 3. 安装 PyTorch 2.8.0 cu128 + 依赖 + Drive 缓存的 sm_120 预编译轮子
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
uv pip install --no-deps -e .
uv pip install "$DRIVE_BASE/wheels/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
uv pip install "$DRIVE_BASE/wheels/flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl" || true

# 4. 从 Google Drive 同步权重到本地 NVMe（比直接 FUSE 读取稳定且快 5~10 倍！）
mkdir -p weights .inductor_cache
rsync -ah --info=progress2 "$DRIVE_BASE/weights/lingbot-world-v2-1.3b-causal-fast/" weights/lingbot-world-v2-1.3b-causal-fast/
rsync -ah --info=progress2 "$DRIVE_BASE/weights/lingbot-world-v2-14b-causal-fast/" weights/lingbot-world-v2-14b-causal-fast/

# 5. 回填 torch.compile 缓存（必须用单文件 tar，切勿直接对数千小文件目录 rsync 读 Drive FUSE！）
if [ -f "$DRIVE_BASE/cache/inductor_cache_g4.tar" ]; then
  tar -xf "$DRIVE_BASE/cache/inductor_cache_g4.tar" -C .
fi
```

> **极大提速小技巧（单文件 Tarball 避坑）**：Google Drive FUSE 遍历数千个小文件极慢且易触发 SSH 空闲断线。第一次在 G4 上编译完成后，把 `.inductor_cache` **打包成单个 `.tar` 文件**存回 Drive（并可删掉旧的散文件目录）：
> ```bash
> tar -cf /content/drive/MyDrive/Colab/CSC4140/cache/inductor_cache_g4.tar -C /content/lingbot-world-v2-realtime .inductor_cache
> ```
> 之后每次重开 G4，单文件 `tar -xf` 仅需 **~1–2 秒** 即可恢复编译缓存，把冷启动从 4 分钟压回 ~35–80 秒！

---

## Step 5：本地 RTX 4070（8 GB）与远程 RTX 5080（16 GB）的精准定位

| 机器 | 硬件规格 | 建议承担角色 | 不建议做的事 |
| :--- | :--- | :--- | :--- |
| **Colab G4** | `RTX PRO 6000 Blackwell`, **96 GB VRAM**, `sm_120`, 48C/176G RAM | **主世界模型推理（16+ FPS）+ 同卡 `LingBot-Map` 3D 重建 + 轻量 VLM/CLIP 裁判** | 不要用来下权重或写普通前端代码（省 CU） |
| **本地 Debian 13** | `RTX 4070 Laptop`, **8 GB VRAM**, 31 GB RAM | **60 FPS CG 前端渲染**（Three.js/ModernGL + GLSL Shader + Homography 延迟掩盖 + 3D 点云雷达小地图）、Colab CLI 编排、SSH 隧道终端、录屏与报告撰写 | 不要强行本地跑 1.3B 主模型（8 GB 必然 OOM） |
| **远程 RTX 5080 服务器** | `RTX 5080`, **16 GB VRAM**, `sm_120` | ① **零 CU 消耗的辅助算力**：独立跑 `LingBot-Map` / DA3 / DepthAnything / RIFE / 本地 VLM 裁判调试；<br>② **公网中转/多人共享后端网关**：如果 5080 有固定 IP，可把 Colab 隧道反代给两位队友同时联调；<br>③ 离线批量生成 `first_frame` 种子图 | 不建议作为 LingBot-World 1.3B 主力卡（16 GB 低于 26.4 GB 峰值，强行 offload 会掉速严重且易 OOM） |

---

## 常见问题速查（Troubleshooting）

1. **`colab new --gpu G4` 返回 HTTP 503 / 400 或暂时无可用容量**：
   - G4（RTX PRO 6000）属于共享动态算力池，高峰期偶发 `HTTP 503` 属正常现象；
   - **会话保留策略（重要）**：在积分充裕时（当前 ~993 CU ≈ 80 小时 G4），**一旦抢到 G4 且处于连续开发/调试时段，不要在短休间隙反复 `stop`/`new`**（既省去重新挂载与 80s 预热，也避免再次遇 503）；**只在外出、睡觉或当天工作彻底结束时执行 `colab stop -s csc4140-g4`**；
   - 可运行合规低频重试脚本 `./.venv/bin/python scripts/colab/acquire_g4.py`（默认每 120–150 秒礼貌重试、带上限与桌面弹窗提醒，不违反 Colab ToS）。
   - 若长时间 503 且急需验证逻辑，本地可先跑 `server.ws_server --backend dry` 或 `scripts/mock_server.py`，或用 CPU VM（`0.08 CU/hr`）预下载 `LingBot-Map` 等权重。
2. **`colab ssh` 报 HTTP 400 Bad/Unsupported Pubkey**：
   - 检查是否误用了 RSA 密钥；务必使用 `ed25519`（`~/.ssh/colab`）。
3. **`colab ssh` 报 HTTP 429**：
   - 单个 Colab VM 仅允许 **1 个并发 SSH 连接**（已实测验证）。
   - **最佳实践**：始终用 `colab exec`（走 Jupyter Kernel，占 **0 个 SSH 槽位**）启动/管理远端推理服务，把唯一的 SSH 槽位专留给 `./scripts/tunnel_g4.sh`；若旧隧道异常中断残留，可运行 `./scripts/tunnel_g4.sh csc4140-g4 30000 --force` 强制接管。
4. **`sageattention` 报 CUDA arch mismatch**：
   - 预编译轮子只针对 `sm_120`（RTX 5090 / RTX PRO 6000 G4 / RTX 5080）；如果切到 L4 (`sm_89`) 或 A100 (`sm_80`)，需 `pip install --no-build-isolation sageattention` 现场源码编译或切回 SDPA/FlashAttention。
5. **会话满 24 小时自动回收**：
   - Colab Pro+/Ultra 单次会话硬上限 24 小时，且停止即清空 `/content`。任何修改过的服务端代码请通过 Git 同步（或每次改动后保存在本地并通过 `colab upload`/SSH 推送），切勿把未提交源码孤留在 `/content`！
