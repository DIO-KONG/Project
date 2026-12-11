# Phase 0 计算资源部署可及性实测记录表

> 对应实验步骤见 [`../docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md`](../docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md)。  
> 请严格填写实测值，用于 Week 1 Milestone 与最终 4–6 页技术报告。

| 指标项 | 实测结果 | 采集日期 / 备注 |
| :--- | :--- | :--- |
| Colab 初始 CU 余额 | `1000.00 CU` | 2026-12-11 (`colab usage`) |
| Colab G4 分配耗时 & 真实 GPU 型号 | `TBD` | `sm___`, `___ GB VRAM` |
| G4 实时 CU 消耗速率 | `TBD` | `colab usage` |
| Drive → `/content` 同步 15 GB 耗时 | `TBD` | `rsync` |
| 首次 `torch.compile` 编译耗时 / 缓存回填热启动耗时 | `TBD` | `.inductor_cache` |
| `lingbot bench --bench_e2e` 首块延迟（TTFF） | `TBD` | `preset=fast` |
| `lingbot bench` 稳态 chunk 时间 & 稳态 FPS | `TBD` | `832×464` / `16f` |
| 120s 连续游玩峰值 VRAM & 剩余 VRAM | `TBD` | 无 OOM（Yes/No） |
| SSH 隧道 16 FPS WebP(50KB) 有效 FPS & P95 RTT | `TBD` | 本地 Debian 13 实测 |
| 远程 5080 主机名 / VRAM / Ping 延迟 | `TBD` | 定位：辅助 / 中转 |
| Phase 0 总消耗 CU | `TBD` | 余额差值 |
