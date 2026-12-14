# 架构心智模型与 Oral Defense 技术答辩要点

> **用途**：确保团队成员（尤其是 Wenhao 在答辩 Q&A 中）对 LingBot-World 2.0 底层推理流程、WebSocket/Cloudflare 推流链路、以及本项目在计算机图形学（CG）中的准确归类有完全精准、零漏洞的理解。

---

## 一、为什么 `wss://...` 不能直接在 Chrome 地址栏打开？

- 浏览器地址栏只接受文档导航协议（`http://`、`https://`），直接输入 `wss://...` 会立刻报 `ERR_UNKNOWN_URL_SCHEME`。
- `wss://colab.diokong.com/v1/realtime_video/generate`（或 Quick Tunnel `wss://<id>.trycloudflare.com/v1/realtime_video/generate`）是 **WebSocket over TLS 协议端点**，正确连接方式是由前端网页（Member B 的 Vite + Three.js 应用）通过 JavaScript 建立连接：
  ```ts
  const ws = new WebSocket("wss://colab.diokong.com/v1/realtime_video/generate");
  ws.binaryType = "arraybuffer"; // 接收 MessagePack 二进制帧
  ```
- 后端当前只挂载了纯 WebSocket 服务（`websockets.serve`），所以直接用 `https://...` 访问根路径也不会返回网页，这是完全正常的。

---

## 二、LingBot-World 2.0（Colab G4 后端）精确推理链路

你的直觉已经非常准确（约 90% 吻合），这里把每个模块的名字、数据形态和细节精确对齐到 `lingbot-world-v2-1.3b-causal-fast` 的真实实现：

### 1. 三路输入模态（全部条件化注入）
1. **初始锚点图像（`first_frame`）**：一张带空间透视结构的 **严格 `16:9`（推荐 `832×464`，水平针孔 `hFOV ≈ 90°`）** RGB 图像（服务端强校验 16:9 并锁定 `832×464` 潜空间，避免 Inductor 重编译），经 **3D Causal VAE Encoder** 压缩到隐空间首帧 latent，作为整个世界的外观与几何锚点。
2. **文本 Prompt（`prompt`）**：经 **UMT5-XXL Text Encoder**（`models_t5_umt5-xxl-enc-bf16.pth`，14B 共享文本编码器）编码为文本条件 Embedding（跨 chunk 缓存在 `crossattn_cache` 中，动态改 Prompt 时通过末帧锚点热切换重新编码）。
3. **连续相机动作 / $SE(3)$ 位姿（`camera_actions` / `se3_pose`）**：
   - 前端按键（WASD/方向键/鼠标）或显式 $SE(3)$ 相机外参 $T_{c2w} \in SE(3)$ 传到 `server/control.py`；
   - 转换为 **OpenCV 坐标系下的帧间相对位姿** $T_{\text{rel}}^{(k)} = (T_{c2w}^{(k-1)})^{-1} T_{c2w}^{(k)}$（限幅角速度 $\le 45^\circ/\text{s}$ 防漂移）；
   - 再结合相机内参 $K$，映射为逐像素的 **Plücker Ray Embeddings**（6 通道射线方向 + 射线矩 $(\mathbf{d}, \mathbf{o}\times\mathbf{d})$），注入 Diffusion Transformer（DiT）作为强几何视角条件！

### 2. 核心生成机制：因果自回归 + 少步蒸馏扩散（Causal Self-Forcing DiT）
- 并不是传统视频扩散模型一次性去噪整段视频，而是 **Chunk-by-Chunk 因果自回归生成（AR-Diffusion）**：
  - 每次生成 **1 个 Chunk = 4 个 Latent = 16 帧 RGB（对应 1.0 秒 @ 16 FPS）**；
  - 主干是 **1.3B WanModelFast DiT**，配合 **KV-Cache 滑动窗口**（`sink_size=6` 锚定首帧记忆 + `local_attn_size=18` 局部时序上下文），实现无限时长连贯探索；
  - 经过 **Self-Forcing / Few-Step 蒸馏**，每个 chunk 仅需极少步数（**4 步 Flow-Matching / ODE 采样去噪**，无需传统 DDIM 50 步），再叠加 **FP8 Rowwise 量化（420/420 Linear）+ SageAttention 2.2 (`sm_120`) + `torch.compile` Inductor**，在 Colab G4 上实测稳态仅 **`0.78–0.83 s / chunk`（19.2–20.3 FPS）**！

### 3. 流式解码与网络传输
- **3D Causal VAE Decoder（流式逐 Latent 解码 `LINGBOT_VAE_STREAM=1, LINGBOT_DECODE_FIRST=1`）**：每解码出 1 个 latent（4 帧 RGB）立刻通过 CUDA Stream 异步拷到锁页内存（Pinned Host Memory）；
- CPU 线程池异步编码为 **WebP（`method=0`）**，打包 **MessagePack** 经 `ws_server.py` → **`cloudflared`（Cloudflare Edge TLS）** 以 **`~6.77 Mbps / 20.29 FPS`** 推流到本地浏览器；
- 本地浏览器由 **WebGL2 + Three.js** 以 **60 FPS** 渲染呈现。

---

## 三、核心定位：本项目在 Computer Graphics 中属于哪一类？

> **最准确、最加分的专业定性**：
> **混合神经-光栅化实时渲染管线（Hybrid Neural-Rasterization Real-Time Rendering Pipeline）**
> —— 即 **「神经世界模型背景生成（Neural Rendering / Generative World Model）」+「经典 WebGL2 实时光栅化前景与图像空间重投影（Classical Rasterization & Image-Based Rendering, IBR）」**。

### 1. 与三大主流图形学范式的清晰对比（答辩时可直接讲）

| 范式 | 场景几何表示 | 像素生成方式 | 优势 / 局限 | 在本项目中的位置 |
| :--- | :--- | :--- | :--- | :--- |
| **传统光栅化（Rasterization）** | 显式三角网格（Mesh）+ 纹理 + 材质 | GPU 顶点/片元着色器投影 | 60 FPS 极低延迟、交互精确；但大世界建模成本极高 | **本地前端全部前景**：3D 实体/载具/准星/特效、PBR 光照、后期 Shader、HUD、以及全屏纹理 quad 显示 |
| **神经辐射场 / 3DGS（NeRF / 3D Gaussian Splatting）** | 显式 3D 高斯椭球或隐式辐射场（静态或预重建） | 可微体渲染 / 泼溅光栅化 | 视角切换 100+ FPS；但**只能看预先扫描/重建好的场景，无法凭空生成新世界或响应文字改写** | **本项目不属于 3DGS**（但 Phase 3 的 `LingBot-Map` 会在后台把生成的视频流实时反推出 3D 点云做碰撞与小地图） |
| **生成式神经渲染 / 世界模型（Generative Neural Rendering / World Model）** | 隐式神经网络权重 + KV-Cache 时空隐状态 | 条件自回归扩散去噪 + 3D VAE 解码 | 仅凭单图+文字即可实时创造无限开放世界与动态事件；但单 chunk 延迟 ~1.4 s、原生仅 16 FPS | **云端世界背景生成器**（LingBot-World 2.0 on Colab G4） |

### 2. 为什么这恰恰是一个极强的 Computer Graphics 项目？（打消「是不是只调了个 AI 模型」的质疑）

答辩时如果评委问 *"这看起来像是在播 AI 视频，你们自己做的 Computer Graphics 核心贡献在哪里？"*，用以下 **4 个硬核 CG 支柱** 精准回应：

1. **严格的 $SE(3)$ 相机几何与双坐标系桥接（Geometry & Camera Math）**：
   - 浏览器 Three.js 使用 **OpenGL 右手系（+X 右, +Y 上, -Z 前）**，世界模型与视觉 SLAM 使用 **OpenCV 坐标系（+X 右, +Y 下, +Z 前）**，需通过基底变换 $B = \text{diag}(1, -1, -1, 1)$ 做 $T_{\text{cv}} = B T_{\text{gl}} B^{-1}$ 严格对齐，并在 $SO(3)$ 上做 SVD 正交投影防数值漂移。
2. **图像空间重投影 / 单应性矩阵延迟掩盖（Image-Based Rendering / Homography Warping, GLSL）**：
   - Phase 0 实测世界模型 `key → pixel` 延迟约 `1.44 s`。为了达到游戏级手感，前端在 GLSL 片元着色器中利用玩家近 16 ms 的相对旋转 $\Delta R$ 和相机内参 $K$ 计算单应矩阵 $H = K \Delta R K^{-1}$，对当前最新视频帧做 **60 FPS 实时纯旋转重投影（Asynchronous Timewarp, ATW — 与 VR 头显原理同源！）**，将转头主观延迟从 `1500 ms` 压到 `< 16.7 ms`！
3. **60 FPS 混合光栅化合成（Hybrid Rasterization Compositing in WebGL2 / Three.js）**：
   - 将 **16 FPS 异步到达的神经背景流**（经双缓冲异步 Ring Buffer + Pacer 解耦）与 **60 FPS 本地光栅化的 3D 前景物体、粒子、扫描线/色差/暗角自定义 GLSL Shader、实时遥测 HUD** 融合在同一 WebGL2 渲染管线中，绝不阻塞主渲染循环。
4. **流式 3D 几何反演与空间碰撞（Phase 3 Bonus：`LingBot-Map 2.0` 实时点云重建与加固）**：
   - 神经视频本身没有显式 Z-buffer / 碰撞体；通过在同一张 RTX PRO 6000（空闲 56.5 GiB VRAM）旁路运行 `LingBot-Map 2.0`，从生成帧中实时恢复 3D 点云与深度几何，驱动前端 **3D 雷达小地图渲染、探索覆盖率统计与防穿墙碰撞检测** —— 真正打通 **Generative 2D → Explicit 3D Geometry → Interactive Gameplay** 的图形学闭环！
   - 答辩可讲的硬核工程加固点：**① 开局 `1.0 s` 确定性侧移+前移校准微运镜**（解决静止开局 8 帧无视差退化，并支持可选首帧真值深度绝对米制标定）；**② 稳态 3 级 `persistent=True/False` KV-Cache 门控**（保护 64 帧滑窗且允许高频率只读查询）；**③ 向量化真多帧体素投票**（修复同帧多像素刷票漏洞，`view_hits` 每帧至多 `+1`）；**④ 世界系垂直躯干带去地面 + 前向/360° 周向 + 2 帧防抖近距贴墙的混合碰撞引擎**（免疫低头误报与天空飞点）。

---

## 四、答辩高频追问速查（30 秒标准回答）

1. **Q：为什么不把模型直接跑在本地笔记本（RTX 4070 8 GB）上？**
   - A：实测 LingBot-World 2.0 1.3B 稳态推理需 ~38.5 GiB GPU 显存（PyTorch 活跃 ~15–17 GB + T5/VAE/Inductor CUDA Graph），且 FP8 + SageAttention 2.2 依赖 Blackwell `sm_120` 硬件加速；采用「云端 G4（RTX PRO 6000 96 GB）推理 + Cloudflare Edge 推流（实测 `20.29 FPS / 6.77 Mbps`）+ 本地 60 FPS WebGL2 渲染」的云边混合架构，既保证实时性又让任意轻薄本浏览器都能流畅游玩。
2. **Q：你们为什么不用 `colab ssh` 直接端口转发，而是引入了 `cloudflared`？**
   - A：我们实测对比过两种链路：`colab ssh -L` 底层经过 Google Jupyter WebSocket 中继代理，吞吐上限仅 **`0.14–0.38 Mbps`（~1.2 FPS）**；改用 `cloudflared` 边缘隧道后实测吞吐提升 **17.8×** 达到 **`6.77 Mbps`（`20.29 FPS` 满速推流）**，且热重置延迟仅 **`639.8 ms`**。
3. **Q：16–20 FPS 的模型输出怎么做到 60 FPS 的流畅体验？为什么不用 RIFE 4× 插帧或 NVIDIA DLSS？**
   - A：核心是**渲染-推理解耦（Render-Inference Decoupling）**，而非强行把 16 FPS 背景插成假 60 FPS：神经背景按原生 `16–20 FPS` 异步刷新在 2 三角形全屏 Quad 上，前端 60 Hz 主循环独立驱动前景 3D 模型、HUD、3D 点云视口与轻量 Homography 视点补偿。不选 RIFE 是因为 4× 跨度下会强制增加缓冲延迟并产生果冻伪影且无法跑在跨平台浏览器；不选 NVIDIA DLSS 是因为其强依赖原生 DX12/Vulkan 引擎的逐像素 3D Motion Vectors、Depth Buffer 及 RTX 40/50 硬件，与纯 2D RGB 世界模型和 WebGL2 浏览器完全不兼容。若需改善 `832×464` 观感，可在本地 WebGL2 Fragment Shader 中采用零额外带宽、核显 `< 0.5 ms` 的纯空间清晰化算法（如 5-tap AMD FidelityFX CAS）。
4. **Q：这看起来只是给 AI 视频加 2D 滤镜（图像处理），真正的 Computer Graphics 在哪里？为什么不在神经世界地面里放 3D 敌人？**
   - A：2D 后处理（暗角/色差等）确实偏图像处理，因此并非我们的 CG 主力；我们的正统 CG 核心在于四块：**① 相机空间 3D 光栅化前景**（真实 3D Mesh、MVP 变换、自定义光照 Shader 及可选的帧全局光色耦合）；**② 图像基渲染（IBR）与相机几何**（$SE(3)$ 运动学、针孔内参 $K$、$H = K \Delta R K^{-1}$ 视角重投影）；**③ 流式 3D 几何重建与点云渲染**（`LingBot-Map 2.0` 体素融合与独立 3D 视口渲染）；**④ 实时异步渲染系统架构**。之所以刻意不在神经背景地面摆放世界系 3D 物体，是因为我们实测出 `LingBot-World 2.0` 缺乏逐帧 Z-buffer 且存在 **`12.6%` Action-Geometry Slip**，强行耦合世界系必然导致滑步与遮挡穿帮——将传统 3D 限定在相机空间前景 + `LingBot-Map 2.0` 独立 3D 视口，是严谨的工程取舍。
