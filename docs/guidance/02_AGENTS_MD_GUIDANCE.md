# 通用 `AGENTS.md` 规范与 AI Harness 团队协作指南

> 本指南面向全体成员及各自使用的 AI 编程助手（Pi、Claude Code、Codex、Cursor 等）。根目录的 [`AGENTS.md`](../../AGENTS.md) 是全队共享的机器可读契约；个人专属环境、凭据边界与云端算力说明放在各自目录（如 `docs/wenhao/`、`docs/member_b/`、`docs/member_c/`）中，避免污染通用规范。

---

## 一、全员与 Agent 必须遵守的 5 条核心红线

1. **先识别用户身份，严守权限边界**：
   - Agent 每次开始会话应先识别并记住当前操作者身份（Wenhao / Member B / Member C），只遵循对应成员的本地环境与工具权限。
   - 云端算力（Colab CLI、Google Drive 权重仓、Hugging Face Token）凭据仅由 Wenhao 持有；其他成员的 Agent 不得尝试触发云端算力命令，如需访问请由对应成员通过微信联系 Wenhao。
2. **工作区环境隔离**：
   - 统一在项目根目录使用局部虚拟环境 `./.venv`（Python 3.12），通过 `./.venv/bin/python`、`./.venv/bin/pip`、`./.venv/bin/pytest` 执行命令，禁止污染系统 Python。
3. **协议先行的前后端解耦**：
   - 修改任何网络帧格式、控制事件或 3D 雷达字段前，必须先更新 [`../protocol.md`](../protocol.md) 并同步维护 `scripts/mock_server.py`，确保全员在无云端 GPU 时也能离线 60 FPS 联调。
4. **Git 洁净与防泄密**：
   - 严禁提交 `.venv/`、`.env`、`weights/`、`wheels/`、`.inductor_cache/`、大体积 `.mp4` 或任何私钥/Token。
5. **学术诚信、代码归属与真实 Profiling**：
   - 严禁伪造、估算或硬编码 FPS、延迟、VRAM 数值；报告数据必须来源于 `benchmarks/` 中真实运行日志。
   - 核心 CG 代码（$SE(3)$ 相机运动学、Homography 延迟掩盖、GLSL Shader、异步 Ring Buffer、3D 点云碰撞）必须写清数学推导与坐标系约定注释，确保答辩时全员可独立推导。
   - 每次重大 AI 辅助脚手架生成、提示词迭代或手动修复关键 Bug 后，顺手在根目录 `AI_Usage_Log.md` 追加一条记录。

---

## 二、仓库标准目录结构

```text
CSC4140/Project/
├── AGENTS.md                       # 根目录总规范（全员维护，个人条目务必简短）
├── README.md                       # 项目总览与复现/启动指南
├── AI_Usage_Log.md                 # 课程必交：AI 辅助与手动排障披露日志
├── requirements-local.txt          # 本地开发与前端通信依赖
├── requirements-server.txt         # 云端推理服务封装依赖
├── .gitignore                      # 忽略环境、权重、密钥与大视频
├── .venv/                          # 本地局部虚拟环境（不入 Git）
├── docs/
│   ├── guidance/                   # 全员通用 Agent & User 指导（本目录）
│   ├── protocol.md                 # WebSocket + MessagePack 通信协议契约
│   ├── wenhao/                     # Wenhao 专属（Colab CLI / G4 / Drive / 5080）
│   ├── member_b/                   # Member B 专属（请改名为个人名称）
│   ├── member_c/                   # Member C 专属（请改名为个人名称）
│   └── report/                     # SIGGRAPH 风格 4–6 页报告工作区
├── scripts/
│   ├── mock_server.py              # 本地离线 Mock 推流器（0 算力消耗，对齐 protocol v0.2）
│   ├── tunnel_g4.sh                # Wenhao 用：Colab G4 SSH 调试隧道（实时推流请用 colab/start_tunnel.py）
│   └── colab/                      # Wenhao 用：Colab 探测、权重下载、G4 启动与 Cloudflare 隧道脚本
├── server/                         # 云端推理、3D 重建与 VLM 裁判后端
├── client/                         # 本地 60 FPS CG 前端、Shader 与 HUD
├── assets/
│   └── first_frames/               # 关卡种子图 (832×464) 与 Prompt 配置
└── benchmarks/                     # 真实 Profiling 日志与消融统计
```

---

## 三、如何为新成员补充 `AGENTS.md` 条目

为控制上下文长度，每个成员在根目录 `AGENTS.md` 中的条目应控制在 **5–10 行以内**，只写 Agent 每次会话必须知道的信息：
- 操作系统、本机 GPU、包管理工具（如 conda/uv/nvm）路径；
- 负责的目录/模块边界；
- 个人详细文档路径（指向 `docs/<你的名字>/`）。

详细配置步骤、排障记录和长篇笔记一律放入 `docs/<你的名字>/`，不要堆在 `AGENTS.md` 中。

---

## 四、团队高效使用 AI Harness 的实践建议

1. **先契约、后实现、再单测**：派发跨模块开发任务前，先让 Agent 对齐 `docs/protocol.md` 与验收测试，减少前后端字段不匹配导致的返工。
2. **分支与提交纪律**：建议按模块开分支（如 `feat/client-hud`、`feat/server-ws`、`feat/gameplay-vlm`），避免多人同时修改 `docs/protocol.md` 或 `AGENTS.md` 产生冲突。
3. **持续更新 `AI_Usage_Log.md`**：遵循 `| 日期 | 成员 | 模块 | 使用工具/模型 | 用途或关键 Prompt | 人工审查与手动修复的 Bug |` 格式随手记录，避免截止前临时补写。
4. **只定方向与契约，积极与用户沟通**：文档中的前端 CG 架构与玩法方案仅代表高层方向参考，不对具体游戏设计或 CG 算法选型做硬性规定；任何 Agent 在敲定具体实现细节前，必须先与对应人类成员主动沟通确认。
