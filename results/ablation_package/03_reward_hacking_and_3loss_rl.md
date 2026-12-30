# 板块三：Reward Hacking 诊断与零超参 3-Loss 离线 RL 消融

- **数据来源**：`results/qwen4_test_normal_report/TEST_NORMAL_FINAL_REPORT.md` & `FINAL_3SPLITS_642_REPORT.md`。

## 1. 离线 `dev57` 7 组 RL 奖励与损失消融（基于同一批 `train90` 449 条有效轨迹，5 Epochs）

| 实验组 | 奖励形式 | Loss 与骨干设置 | `novel_top8_recall` ↑ | `novel_exp4_recall` ↑ | `explore4_repeat` ↓ | `kl451` ↓ | 综合分 `score` ↑ |
|---|---|---|---:|---:|---:|---:|---:|
| `phase2_guided` (起点) | — | — | 54.69% | 38.73% | 14.01% | 0.0000 | 0.4768 |
| `stage5_e3` (旧在线 RL) | 旧奖励 (无新颖性门控) | 旧 5-Loss + E2E | 51.74% | 37.33% | **40.56%** *(Reward Hacking!)* | 0.0075 | 0.3142 |
| `offline_awr_2loss_freeze` | 12 魔数 v2 | 2-Loss (`AWR + KL_local`) + 冻结 | 59.38% | 45.07% | 8.08% | 0.0000 | 0.5533 |
| `offline_clipis_infonce_3loss_freeze` | 12 魔数 v2 | 3-Loss + 冻结 | **60.94%** | 46.48% | 1.91% | 0.0000 | **0.5998** |
| `offline_clipis_infonce_3loss_e2e` | 12 魔数 v2 | 3-Loss (`KL_451=0.5`) + 微调 GRU | 59.90% | 48.03% | **0.50%** | 0.0267 | 0.5951 |
| `offline_3loss_e2e_zerohp` | **零超参统一** | 3-Loss (`KL_451=0.5`) + 微调 GRU | 59.38% | 48.05% | 1.00% | 0.0239 | 0.5875 |
| **`offline_3loss_e2e_zerohp_kl1`** | **零超参统一** | **3-Loss (`KL_451=1.0`) + 微调 GRU** | 60.42% | **49.35%** | **1.31%** | 0.0185 | 0.5967 |

## 2. 端到端官方 `test_normal`（168 题，统一 `24k/20步`，Qwen4-35B-A3B `high`）六组同口径终局对照

| 组别 | 定位 | TGC ↑ | SGC ↑ | UnitPass ↑ | `cur_cov` | `vis_cov` ↑ | `true_miss` ↓ | AvgSteps ↓ | `llm_error` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v4.1: decoupled_dep_v2` (Ours)** | **解耦双塔 + 运行时 GRU + 零超参 RL** | **85.1% (143/168)** | 76.8% | **92.8%** | 13.1% | **90.3%** | **9.7%** | **10.45** | **0** |
| `Group 6: offline_3loss_e2e_zerohp` | 耦合 E2E + 零超参 3-Loss RL | 84.5% (142/168) | 75.0% | **92.8%** | 56.0% | 84.7% | 15.3% | 10.57 | 5 |
| `Group 4: offline_3loss_freeze` | 耦合 + 12 魔数 3-Loss (冻结 GRU) | 84.5% (142/168) | **78.6%** | 91.6% | 50.7% | 83.0% | 17.0% | 10.79 | 5 |
| `Group 1: phase2_guided` | 上一代冻结 GRU + MLP 残差头 | 83.3% (140/168) | **78.6%** | 91.9% | 50.7% | 79.1% | 20.9% | 10.82 | 4 |
| `Group 2: stage5_e3` | 旧 5-Loss 在线 RL (Reward Hacking) | 78.0% (131/168) | 69.6% | 88.2% | 61.6% | 71.8% | 28.2% | 11.31 | — |
| `Group 3: frozen_static` | 静态冻结检索基线 | 77.4% (130/168) | 67.9% | 87.4% | 40.6% | 40.6% | 59.4% | 11.40 | — |
