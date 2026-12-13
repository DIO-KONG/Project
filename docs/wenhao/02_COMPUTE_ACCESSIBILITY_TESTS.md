# Wenhao 专属：计算资源部署可及性试验手册（Phase 0 Playbook）

> 本文档位于 `docs/wenhao/`，仅由 **Wenhao**（及其 Agent 在非交互边界内）执行。环境前置配置见 [`01_COLAB_ENVIRONMENT_SETUP.md`](./01_COLAB_ENVIRONMENT_SETUP.md)，实测记录请同步回填至 [`../../benchmarks/phase0_accessibility_report.md`](../../benchmarks/phase0_accessibility_report.md)。
>
> **目标**：在正式写一行游戏业务代码之前（建议 Day 1 内完成），用最小的时间和 Compute Units（预计总耗 **< 5 CU**，不到 1000 CU 额度的 **0.5%**），端到端验证所有计算资源的**连通性、算力架构、显存余量、吞吐 FPS、跨公网隧道延迟**，并直接产出 Week 1 Milestone 所需的 **Baseline 真实实测数据**。

---

## 实验总览与预算规划

| 实验编号 | 验证对象 | 使用算力 | 预计耗时 | 预计 CU 消耗 | 通过标准（Go / No-Go） |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Test 0** | 本地环境 + `colab` CLI 鉴权 + 余额 | 本地 Debian 13 | 5 min | **0 CU** | `.venv` 就绪，`colab usage` 返回正常余额 |
| **Test 1** | Colab G4 (`RTX PRO 6000`) 分配与硬件探测 | Colab `--gpu G4` | 3 min | **~0.5 CU** | 成功拿到 `sm_120` + 96 GB VRAM + 48C/176G RAM |
| **Test 2** | Drive 挂载 + 15 GB 权重/轮子持久化 | Colab **CPU VM** | 10–15 min | **~0.02 CU** | `MyDrive/Colab/CSC4140/` 文件完整性 100% 通过 |
| **Test 3** | `LingBot-World 2.0 (1.3B)` 首次编译 + Benchmark + 120s 压测 | Colab `--gpu G4` | 15 min | **~2.5 CU** | `lingbot bench` 跑通且 **≥15 FPS**，120s 无 OOM，缓存已回存 Drive |
| **Test 4** | SSH 隧道 + 832×480 WebP 16FPS 端到端网络延迟压测 | Colab G4 ↔ 本地 4070 | 5 min | **~0.8 CU** | 端口转发稳定，16 FPS 码流不丢包、单帧传输 RTT < 120 ms |
| **Test 5** | 远程 `RTX 5080` 连通性 & G4 同卡双模型（World + Map）显存余量 | 5080 + Colab G4 | 5 min | **~0.8 CU** | 明确 5080 角色；确认 G4 跑 World 后剩余显存 **≥60 GB** |

---

## Test 0：本地基线与 Colab CLI 认证探测（0 CU）

在项目根目录激活 `.venv` 后运行：

```bash
cd /home/wenhao/Workspace/CSC4140/Project
eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate /home/wenhao/Workspace/CSC4140/Project/.venv

# 1. 验证本地工具链与 GPU
python --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
ls -la ~/.ssh/colab*

# 2. 验证 Colab CLI 登录、账户身份与当前 CU 余额
colab whoami
colab usage
colab sessions
```

**预期结果**：
- `python --version` 为 `3.12.x`；
- `~/.ssh/colab` 与 `.pub` 存在；
- `colab usage` 显示正的 `Current balance: XXXX compute units` 且 `Active assignments: 0`。

---

## Test 1：Colab G4（RTX PRO 6000）抢占与算力规格验证（~0.5 CU）

验证你的 Google One Ultra 账户是否能通过 CLI 稳定申请到 `G4`，并确认其真实 CUDA 算力版本号（`compute capability` 必须为 `12.0`，才能零编译直接加载 `sm_120` 预编译轮子）：

```bash
# 1. 申请 G4 会话（记录分配耗时）
time colab new -s csc4140-probe --gpu G4

# 2. 执行一次性硬件探针（已脚本化为 scripts/colab/probe_hardware.py）
colab exec -s csc4140-probe -f scripts/colab/probe_hardware.py

# 3. 顺便验证实时 CU 消耗速率与 SSH 连通性（注意显式传 -i ~/.ssh/colab）
colab usage
colab ssh -s csc4140-probe -i ~/.ssh/colab -- 'nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv'

# 4. 探测完毕立刻关机！
colab stop -s csc4140-probe
```

**关键观察点**：
- `arch: sm_120`、`VRAM: ~95.6 GB`（97,887 MiB）、`/content free disk: ~200+ GB`；
- 若 `G4` 排队超时（偶发），同步测一次 `colab new -s csc4140-l4 --gpu L4` 确认备选路径可用性，测完即 `colab stop`。

---

## Test 2：Google Drive 权重仓下载与完整性验证（CPU VM, ~0.02 CU）

按照 [`01_COLAB_ENVIRONMENT_SETUP.md`](./01_COLAB_ENVIRONMENT_SETUP.md) Step 3，在**廉价 CPU VM** 上执行：

```bash
colab new -s csc4140-dl
colab drivemount -s csc4140-dl        # 人工在本地终端完成浏览器授权

source .env
colab exec -s csc4140-dl --env HF_TOKEN="$HF_TOKEN" -f scripts/colab/download_weights.py

# 校验目录体积与关键文件完整性（已脚本化）
colab exec -s csc4140-dl -f scripts/colab/verify_drive_weights.py

colab stop -s csc4140-dl
```

---

## Test 3：G4 推理引擎冒烟、Baseline Benchmark 与 120s 稳定性压测（~2.5 CU）

本测试直接完成官方 Week 1 的所有核心验证，并缓存 `.inductor_cache` 供未来 9 天秒级热启动：

```bash
# 1. 启动 G4 并挂载 Drive
colab new -s csc4140-g4 --gpu G4
colab drivemount -s csc4140-g4

# 2. 执行 bootstrap_g4.sh（见 01_COLAB_ENVIRONMENT_SETUP.md Step 4），同时计时 Drive → NVMe 同步耗时
time colab ssh -s csc4140-g4 -i ~/.ssh/colab -- bash < scripts/colab/bootstrap_g4.sh

# 3. 验证预编译 sm_120 内核加载
colab ssh -s csc4140-g4 -i ~/.ssh/colab -- 'cd /content/lingbot-world-v2-realtime && . .venv/bin/activate && python -c "import torch, sageattention, torchao, diffusers; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability())"'

# 4. 首次编译预热 + 标准速度基准测试（10 chunks: 5 预热 + 5 稳态，输出首帧延迟、s/chunk、FPS）
colab ssh -s csc4140-g4 -i ~/.ssh/colab -- 'cd /content/lingbot-world-v2-realtime && . .venv/bin/activate && lingbot bench --bench_e2e'

# 5. 将编译好的 .inductor_cache 打包为单个 tar 回存 Google Drive（避免 FUSE 小文件风暴，下次恢复仅 ~1 秒！）
colab ssh -s csc4140-g4 -i ~/.ssh/colab -- 'mkdir -p /content/drive/MyDrive/Colab/CSC4140/cache && tar -cf /content/drive/MyDrive/Colab/CSC4140/cache/inductor_cache_g4.tar -C /content/lingbot-world-v2-realtime .inductor_cache'

# 6. 连续 120 秒无头交互压测（直接验证 Rubric 30% 的 “2+ 分钟不 OOM、不崩” 硬指标）
colab ssh -s csc4140-g4 -i ~/.ssh/colab -- 'cd /content/lingbot-world-v2-realtime && . .venv/bin/activate && SDL_VIDEODRIVER=dummy lingbot play --headless-seconds 120'
```

> **顺手记录显存余量**：在第 6 步运行期间，另开一个终端用 `colab exec`（不占 SSH 槽位）跑 `echo '!nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv' | colab exec -s csc4140-g4`，记下峰值显存和剩余显存（预期已用 ~27–30 GB，剩余 **~65+ GB**）。

---

## Test 4：SSH 隧道与跨公网 16 FPS 视频流延迟压测（~0.8 CU）

在写正式游戏服务端之前，先用最小 Echo/推流压测验证 **Colab G4 → SSH Tunnel → 本地 Debian 13** 的实际吞吐和抖动（确保 832×480 WebP @ 16 FPS 不会堵死在校园网/公网隧道上）：

### 1. 计算理论带宽需求
- 单帧 `832×480` WebP (quality=85~92) 约 **35–65 KB**；
- `16 FPS` 持续码率约为 **0.56 – 1.04 MB/s（4.5 – 8.3 Mbps）**；
- 普通宽带/校园网完全吃得下，但需实测 **TCP 隧道 RTT 与 P95 抖动**。

### 2. 最小化实测步骤（复用当前 `csc4140-g4` 会话）

> **重要**：Colab 单 VM 仅允许 **1 个并发 SSH 连接**（已实测），因此**先用 `colab exec`（走 Jupyter Kernel，不占 SSH 槽位）在远端后台起服务，再由 `./scripts/tunnel_g4.sh` 独占唯一 SSH 隧道**！

**终端 A（用 `colab exec` 在 G4 后台启动 16 FPS 模拟推流器，推送 160 帧 50 KB 帧）**：
```bash
cat <<'PY' | colab exec -s csc4140-g4
import asyncio, struct, subprocess, threading, time
subprocess.run(["pip", "install", "-q", "websockets"], check=True)
import websockets

payload = bytes([128] * 50000)  # 50 KB/frame 模拟 832x480 WebP

async def handler(ws):
    for i in range(160):
        t0 = time.monotonic()
        await ws.send(struct.pack("!Id", i, t0) + payload)
        await ws.recv()
        await asyncio.sleep(max(0.0, 1.0 / 16.0 - (time.monotonic() - t0)))

def run_bg():
    async def main():
        async with websockets.serve(handler, "127.0.0.1", 30000, max_size=2**22):
            await asyncio.Future()
    asyncio.run(main())

threading.Thread(target=run_bg, daemon=True).start()
print("Echo WS listening on Colab 127.0.0.1:30000")
PY
```

**终端 B（本地建立唯一 SSH 端口转发隧道）**：
```bash
./scripts/tunnel_g4.sh csc4140-g4 30000
```

**终端 C（本地测量 160 帧真实 RTT、有效 FPS 与带宽）**：
```bash
python - <<'PY'
import asyncio, time, statistics, websockets

async def test():
    rtts = []
    t_start = time.monotonic()
    async with websockets.connect("ws://127.0.0.1:30000", max_size=2**22) as ws:
        for _ in range(160):
            t0 = time.monotonic()
            _ = await ws.recv()
            await ws.send(b"ok")
            rtts.append((time.monotonic() - t0) * 1000.0)
    elapsed = time.monotonic() - t_start
    print(f"Frames: 160 | Elapsed: {elapsed:.2f}s | Eff FPS: {160/elapsed:.2f}")
    print(f"RTT ms -> median: {statistics.median(rtts):.1f} | p95: {sorted(rtts)[152]:.1f} | max: {max(rtts):.1f}")

asyncio.run(test())
PY
```

**判定标准**：
- 理想：`Eff FPS ≥ 15.5`，`median RTT < 80 ms`，`p95 < 150 ms` → 直接采用 WebP + MessagePack 经 SSH 隧道直连；
- 若出现明显抖动（如校园网对长连接限速）：可切至 **JPEG (quality 80) / H.264 帧内编码** 或 **通过 5080 服务器 / Cloudflare Tunnel 中转**。

---

## Test 5：远程 RTX 5080 核验与 G4 双模型并发可行性（~0.8 CU）

1. **核验你的 5080 服务器**（替换 `<5080-host>` 为你 `~/.ssh/config` 中对应主机，如 `10.0.1.3`）：
   ```bash
   ssh <5080-host> 'nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv && df -h ~ && python3 --version'
   # 顺便测本机到 5080 的延迟
   ping -c 5 <5080-ip>
   ```
2. **验证 Colab G4 96 GB 双模型余量**：
   - 在 `csc4140-g4` 上记录 `lingbot-world-v2-realtime` 稳态峰值显存（预期 ~26.4–30 GB）；
   - 确认剩余 **>60 GB VRAM** 后，Day 4–5 即可放心在同卡加载 `LingBot-Map`（~6–10 GB）和轻量 CLIP/SigLIP 或 VLM 裁判（~4–8 GB），总显存 < 50 GB，留有近一倍安全余量！
3. **工作流与停机策略**：
   - 若接下来还要继续推进 Phase 1/2 调试且积分充裕，**可保持 `csc4140-g4` 运行复用**（避免高峰期重抢遇到 HTTP 503）；仅在**外出、睡觉或当日收工**时执行停机止损：
   ```bash
   colab stop --all
   colab sessions
   colab usage
   ```

---

## Phase 0 实测数据记录表（完成后填入，直接用于 Week 1 与最终技术报告）

> 将实测结果另存一份到 `benchmarks/phase0_accessibility_report.md`（或 JSON），严禁估算填写。

| 指标项 | 实测结果 | 采集日期 / 备注 |
| :--- | :--- | :--- |
| Colab 初始 CU 余额 | `_____ CU` | `colab usage` |
| Colab G4 分配耗时 & 真实 GPU 型号 | `___ s` / `___________` | `sm___`, `___ GB VRAM` |
| G4 实时 CU 消耗速率 | `_____ CU/hr` | `colab usage` |
| Drive → `/content` 同步 15 GB 耗时 | `_____ s` | `rsync` |
| 首次 `torch.compile` 编译耗时 / 缓存回填热启动耗时 | `___ s` / `___ s` | `.inductor_cache` |
| `lingbot bench --bench_e2e` 首块延迟（TTFF） | `_____ ms` | `preset=fast` |
| `lingbot bench` 稳态 chunk 时间 & 稳态 FPS | `_____ s/chunk` / `_____ FPS` | `832×464` / `16f` |
| 120s 连续游玩峰值 VRAM & 剩余 VRAM | `_____ GB` / `_____ GB` | 无 OOM（Yes/No） |
| SSH 隧道 16 FPS WebP(50KB) 有效 FPS & P95 RTT | `_____ FPS` / `_____ ms` | 本地 Debian 13 实测 |
| 远程 5080 主机名 / VRAM / Ping 延迟 | `_____` / `16 GB` / `___ ms` | 定位：辅助 / 中转 |
| Phase 0 总消耗 CU | `_____ CU` | 余额差值 |
