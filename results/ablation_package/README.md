# AppWorld v2（`v4.1` 终局版）消融实验打包总索引

本目录汇总了论文写作与投稿补充材料所需的全部轻量化消融实验结果（均自动核对自原始运行日志与 9 文件轨迹）。

## 目录结构

1. [`UPLOAD_MANIFEST.md`](UPLOAD_MANIFEST.md) — **先看这个**：明确逐文件列出【该进正文 / 进附录 / 可上传 Git】vs【不需要或严禁上传】
2. [`01_wave1_v41_ablations.md`](01_wave1_v41_ablations.md) & [`01_wave1_v41_ablations.csv`](01_wave1_v41_ablations.csv) — **板块一**：`v4.1` 30 组单变量消融全表 + `PureZeroShot` + `Stage 1 Only` + 4-Seed 均值方差
3. [`02_pool_and_top8_ablations.md`](02_pool_and_top8_ablations.md) — **板块二**：`Hybrid Pool v2` 三要素、`app_cap` 帕累托扫描、`auth_floor` 负结果、`Top-8` 通道 B 预留 `rk∈{0..3}`
4. [`03_reward_hacking_and_3loss_rl.md`](03_reward_hacking_and_3loss_rl.md) — **板块三**：Reward Hacking 诊断（7 组离线 RL）+ `test_normal (168)` 六组同口径终局对照
5. [`04_executor_and_controls.md`](04_executor_and_controls.md) — **板块四 & 五**：`dev57 (64k/40步)` 三组同口径对照、`pilot15` 思考模式、早期 Phase 1 背景消融
