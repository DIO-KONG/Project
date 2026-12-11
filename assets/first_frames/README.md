# `assets/first_frames/` — 自定义关卡锚点图与 Prompt 配置

## 规范
- 推荐分辨率：**`832×480`**（16:9 / 对齐 Wan2.2 VAE `832×464` 或 `832×480` 潜空间）。
- 推荐格式：JPEG / PNG / WebP（单图 < 1 MB，可直接提交到 Git）。
- 每个关卡建议成对存放：
  - `level_01.jpg`（Blender 渲染 / 概念图种子帧）
  - `level_01.yaml`（初始 `prompt`、目标遗物描述、动态事件 Prompt 列表）
- 请在根目录 `AI_Usage_Log.md` 中记录生成种子图所使用的工具与关键 Prompt。
