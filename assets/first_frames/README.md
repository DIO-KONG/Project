# `assets/first_frames/` — 自定义关卡锚点图与 Prompt 配置

## 规范
- **推荐分辨率**：**`832×464`**（与 `lingbot-world-v2-realtime` Wan2.2 VAE 潜空间精确对齐，宽高比 `1.7931`）。
- **推荐格式**：JPEG / PNG / WebP（单图 < 1 MB，可直接提交到 Git）。
- **采集来源与透视建议**（具体美术风格由线 C 结合团队讨论自主决定）：
  - **优先推荐 Unity / UE / Blender 渲染**：相机采用标准无畸变针孔透视（垂直 FOV 约 `45°–55°`，与模型默认内参接近），透视几何最稳；若能顺手导出同分辨率真实米制深度图 `level_XX_depth.npy`（float32，单位米），还可供后端 `LingBot-Map 2.0` 做外部绝对米制尺度标定。
  - **亦可使用 AIGC 概念图**：提示词须保证第一人称平视视角、标准焦距、无鱼眼畸变、前方留有清晰可通行通道（避免贴墙死胡同）。
- **命名建议**：成对存放 `level_01.jpg` + `level_01.yaml`（初始 `prompt`、动态事件 Prompt 等；如有真实深度可配 `level_01_depth.npy`）。
- 请在根目录 [`AI_Usage_Log.md`](../../AI_Usage_Log.md) 中记录生成种子图所使用的工具与关键 Prompt。
