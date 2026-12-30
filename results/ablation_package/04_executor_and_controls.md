# 板块四 & 五：执行器思考模式、`dev57 (64k/40步)` 同口径对照与早期 Phase 1 背景消融

## 1. `dev57` 统一 `64k/40步` 三组同口径完赛对照（均 `57/57`, `0 llm_error`）

| 实验组 | TGC | SGC | UnitPass | `cur_cov` | `reuse_vis` | `vis_cov` | `true_miss` | AvgSteps | AvgTokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev57_qwen4_high_64k40_decoupled_dep_v2` | **91.2%** (52/57) | 73.7% (14/19) | 97.6% (284/291) | 15.3% | 79.8% | **95.1%** | 4.9% | 9.11 | 63,169 |
| `dev57_qwen4_high_64k40_pure_zs_blend_dedup` | **93.0%** (53/57) | 84.2% (16/19) | 97.6% (284/291) | 18.8% | 75.3% | **94.1%** | 5.9% | 9.33 | 66,078 |
| `dev57_qwen4_high_64k40_group6_zerohp` | **94.7%** (54/57) | 89.5% (17/19) | 97.9% (285/291) | 66.6% | 31.7% | **98.3%** | 1.7% | 9.26 | 58,619 |

> *论文解读：`dev57` 仅含训练集已见的 5 个 App，耦合记忆型 `Group 6` 享有域内记忆优势（`94.7%`），而 `v4.1`（仅 `0.64M` 参数）以最短步数（`9.11`）和更高 `vis_cov`（`95.1% > 94.1%`）稳住域内底盘，同时在含 90.4% 未见 App 的 `tc417` 实现 `82.7% TGC / 94.8% UnitPass / 91.8% 未见 App 可见率`（`Group 6` 在 `tc` 上发生 OOD 坍缩，`amazon` 可见率跌至 `4.6%`）。*

## 2. 执行器与思考模式消融（`pilot15`, `qwen4_v1`, `max_steps=20`，放附录）

| 组别 | 模型与思考模式 | TGC | UnitPass | 工具调用错误率 | AvgSteps | AvgTokens |
|---|---|---:|---:|---:|---:|---:|
| E1 | `Qwen3-Coder-30B-A3B` (`default`) | 6.7% (1/15) | 51.5% | **21.0%** | 6.20 | 27,669 |
| E2 | `Qwen4-35B-A3B` (`off`) | 53.3% (8/15) | 86.8% | 0.0% | 10.27 | 66,599 |
| E3 | `Qwen4-35B-A3B` (`low`) | 86.7% (13/15) | 94.1% | 0.0% | 8.53 | 49,892 |
| **E4** | **`Qwen4-35B-A3B` (`high`)** | **93.3% (14/15)** | **95.6%** | **0.0%** | **8.67** | 51,610 |

## 3. 早期 Phase 1 历史消融（仅作 Motivation 动机 / 附录索引，不混入 `v4.1` 主方法）

- **输入模态与骨干**（`results/phase1_official_train90_dev57_summary.md`，`dev57` 离线 `H@8`）：`frozen_static (0.4419)` → `GRU instruction_only (0.8123)` → `GRU +history (0.9268)` → `GRU full +return (0.9371)` vs `Transformer full (0.8342)`。
- **长尾去压消融 6 组**（`results/phase1_longtail_ablation_summary.json`）：`baseline_ce` (`novel_h32=0.8792`, `dead_rescued=0`) → `logit_adj_0.5` (`novel_h32=0.9082`, `dead_rescued=4`)；配合 Sonnet `dev57` 沙盒（`CE 36.8% → LogitAdj 54.4%`），用于 Motivation 证明**离线单步 `H@8` 高 ≠ 闭环 `TGC` 高**。
