# 消融实验与项目产物上传 / 投稿归属清单（UPLOAD_MANIFEST）

本清单同时明确 **① 论文写作归属（正文 vs 附录 vs 不入文）** 与 **② 仓库 / 补充材料上传边界（可以上传 vs 不需要/禁止上传）**。

---

## 一、明确【可以并应该上传】的轻量化核心文件（总计 < 500 KB）

### A. 消融实验打包目录（直接随代码库 / 论文补充材料上传）
| 文件 | 大小级 | 论文归属 | 用途 |
|---|---:|---|---|
| `results/ablation_package/README.md` | ~3 KB | 开源仓库说明 | 全套消融总索引 |
| `results/ablation_package/01_wave1_v41_ablations.csv` | ~5 KB | **正文 Table 3 + 附录** | 30 组 `v4.1` 单变量消融原始机读数据（可直接画图/转 LaTeX） |
| `results/ablation_package/01_wave1_v41_ablations.md` | ~8 KB | **正文 Table 3 + 附录** | 30 组消融 + `PureZeroShot` + `Stage 1 only` + 4-Seed 均值方差 |
| `results/ablation_package/02_pool_and_top8_ablations.md` | ~4 KB | **正文 Analysis + 附录** | `Hybrid Pool v2` 三要素、`app_cap` 帕累托、`auth_floor` 负结果、`rk∈{0..3}` |
| `results/ablation_package/03_reward_hacking_and_3loss_rl.md` | ~4 KB | **正文 Table 1 / 4** | Reward Hacking 诊断（7 组离线 RL）+ `test_normal 168` 六组同口径终局表 |
| `results/ablation_package/04_executor_and_controls.md` | ~4 KB | **正文 Analysis + 附录** | `dev57 64k/40` 三组同口径、`pilot15` 思考模式、Phase 1 动机消融 |
| `results/ablation_package/UPLOAD_MANIFEST.md` | ~4 KB | 归档规范 | 本上传边界清单 |

### B. 主实验终局与误差审计摘要（轻量 `.md` / `.json`，建议同步上传）
| 文件 | 论文归属 | 说明 |
|---|---|---|
| `results/paper_audit/local_642_v2_audit.md` & `.json` | **正文 Table 1 & 2 + Fig. 4** | 642 题三集 `v4.1` 统一重算主指标、分 App 可见率、失败归因与 Role 转移矩阵 |
| `results/paper_audit/dev57_64k40_3groups_audit.md` & `.json` | **正文 Analysis / 附录** | `dev57 64k/40` 三组统一口径审计 |
| `results/paper_audit/wave1_offline.log` (84 KB) | 开源可复现日志 | 30 组 `Wave 1` 完整原始运行日志（审稿人可核查每 epoch 曲线） |
| `results/qwen4_test_normal_report/FINAL_3SPLITS_642_REPORT.md` | 主实验参考 | 三集 642 题终局报告 |
| `results/qwen4_test_normal_report/TEST_NORMAL_FINAL_REPORT.md` | Reward Hacking 参考 | `test_normal` 五组对比报告 |
| `results/qwen4_test_normal_report/DECOUPLED_DEP_VS_LEGACY_GRU.md` | 方法对照参考 | `v4.1` vs 旧 GRU 完整对照 |
| `results/phase1_official_train90_dev57_summary.md` & `phase1_longtail_ablation_summary.json` | Motivation / 附录 | Phase 1 离线消融轻量化原始摘要 |

### C. 核心主线代码（应提交至开源代码仓）
- `appworld_v2/decoupled_dep_model.py`（终局模型 `v4.1`，含消融开关）
- `appworld_v2/scripts/build_structured_io_cache.py`、`train_decoupled_dep.py`、`collect_trajectories.py`、`analyze_paper_results.py`、`train_offline_rl.py`
- `appworld_v2/data_store/2_splits/appworld_official_train90_dev57.json`

---

## 二、明确【不需要上传 / 严禁上传】的文件

| 类别与路径 | 不上传原因 | 建议处理方式 |
|---|---|---|
| **1. 原始全量轨迹大文件** `trajectories/`（数百 MB JSONL） | 单目录 26–300+ MB，含完整多轮 Prompt/响应，远超 Git / OpenReview 补充材料大小限制 | 留在本地/网盘备份；只上传 `results/paper_audit/*.json` 聚合统计，开源时可放 HuggingFace Dataset 或仅放 2 条脱敏样例 |
| **2. 二进制模型权重与向量缓存** `appworld_v2/data_store/4_runs/**/*.pt`、`3_caches/**/*.npz` | 权重和嵌入缓存为大体积二进制文件（且可由公开脚本 `build_structured_io_cache.py` + `train_decoupled_dep.py` 5 分钟复现） | 不推 Git；录用后如需释放 `decoupled_dep_gru_v2/best_model.pt`（仅 2.5 MB）可单独挂 GitHub Release / HuggingFace |
| **3. 本地运行过程日志** `logs/*.log` | 过程调试与重连日志，非正式实验产物 | 不上传（已在 `.gitignore` 或清理） |
| **4. 中间草稿 / 汇报型 Word 文档与旧待办** `实验说明todo.md`、`新一代解耦依赖动态检索框架设计思路详解.docx`、`DecoupledDependencyRetriever_技术实现报告.docx`、`results/qwen4_overnight_report/REPORT_FOR_ADVISOR.md` | 含中文过程讨论、阶段快照（如旧 `29/168` 中断快照）及导师内部沟通记录，**易与终局数字口径冲突** | **绝不上传开源仓库或论文补充材料**，仅本地自留参考 |
| **5. 过时的旧代际 / 过渡实验产物** `v0` 旧方案、`train_phase2_reinforce.py`、`train_phase2_e2e.py`、`diagnose_slot8_replacement.py`、`results/sandbox_dev57_*.md`、`unified_e2e_warmstart_*`、`test_challenge_strat102_s42.txt`、`local_tc102_v2_audit.md` | 属于已淘汰的早期版本或已决定弃用的 `tc102` 抽样子集；混上传会干扰审稿人对 `v4.1` 主线的理解 | 不进论文主表、不进补充材料（若开源代码仓保持极简，仅保留 `v4.1` 主线 + `train_offline_rl.py`） |
| **6. 敏感与外部第三方目录** `.env`、`external/`、`.DS_Store` | 含 API Key / 第三方 AppWorld 源码 / 系统垃圾文件 | **严禁上传**（保持在 `.gitignore`） |
