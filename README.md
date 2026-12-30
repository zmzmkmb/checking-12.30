# Decoupled Dependency Dynamic API Retriever (`v4.1`) for AppWorld

本仓库仅保留**最新终局版实验框架（`v4.1`：`DecoupledDependencyRetriever`）**与**完整消融实验及终局审计记录**。

在冻结代码执行大模型（本地量化 `Qwen4-35B-A3B`，`thinking_mode=high`）与冻结文本编码器（`Qwen/Qwen3-Embedding-0.6B`, `1024d`）、每轮严格仅注入 **Top-8 API 文档** 的闭环 AppWorld 沙盒下，仅训练 **`642,689`（`2.5 MB`）** 轻量参数的外置动态检索器，解决两大核心痛点：

1. **OOD 未见 App 坍缩**：将打分解耦为“完全冻结的结构化供需双塔锚点 $S_{\text{ZS}}(q,a)$” + “跨 App 运行时反馈 `GRU(128)` 依赖残差 $\Delta S_{\text{GRU}}(h_{<t}, a)$（末层零初始化 + $t=0$ 归零门控）” - “已见工具去重惩罚 $\alpha\cdot\mathbb{I}[a\in\mathcal{V}_{<t}]$”，并在 Stage 1 采用 **Domain-Masked InfoNCE + 30% Task-Dropout**。
2. **长上下文多轮 RL 的 Reward Hacking**：Stage 2 采用 **0 塑形超参的因果边际归因奖励**（仅含标准折扣因子 $\gamma=0.95$）+ `task_id` 分组 Advantage 归一化 + 极简 3-Loss（`ClipIS + KL_ref + Aux InfoNCE`）离线训练。

---

## 1. 全量三集（642 题）终局实测成绩（`Qwen4-35B-A3B high`, Top-8）

| 数据集 | 推理配置 | 题数 (场景) | TGC ↑ | SGC ↑ | UnitPass ↑ | `vis_cov` ↑ | `true_miss` ↓ | AvgSteps | `llm_error` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev57`** | `24k/20步` | `57` (`19`) | **91.2%** (`52/57`) | 78.9% | **95.5%** (`278/291`) | **95.2%** | 4.8% | **8.96** | 1 |
| **`test_normal`** | `24k/20步` | `168` (`56`) | **85.1%** (`143/168`) | 76.8% | **92.8%** (`999/1077`) | **90.3%** | 9.7% | **10.45** | **0** |
| **`test_challenge`** *(90.4% 未见 App)* | `64k/40步` | `417` (`139`) | **82.7%** (`345/417`) | **71.9%** | **94.8%** (`3175/3348`) | **89.5%** | 10.5% | 15.25 | **0** |

- **`test_challenge` 未见 4 App 合计真实可见率达 `91.8%`（`14,494/15,791`）**：`amazon 91.2%`、`gmail 93.1%`、`todoist 81.6%`、`splitwise 57.0%`（旧耦合分类器 `amazon` 仅 `4.6%`）。
- 完整逐项审计见 [`results/FINAL_3SPLITS_642_REPORT.md`](results/FINAL_3SPLITS_642_REPORT.md) 与 [`results/paper_audit/local_642_v2_audit.md`](results/paper_audit/local_642_v2_audit.md)。

---

## 2. 消融实验核心结论速览（全量 30+ 组已归档）

完整数据与 CSV 表格见 [`results/ablation_package/`](results/ablation_package/README.md)：

| 消融板块 | 文件 | 核心验证结论 |
| :--- | :--- | :--- |
| **板块一：`v4.1` 架构与两阶段训练单变量消融（30 组）** | [`01_wave1_v41_ablations.md`](results/ablation_package/01_wave1_v41_ablations.md) / [`.csv`](results/ablation_package/01_wave1_v41_ablations.csv) | 解冻锚点致 OOD `tc32 -11.1pp / gmail -37.7pp`；去入参向量 `tc32 -6.9pp / gmail -35.2pp`；去 GRU 时序（`MLP`）`tc32 -7.7pp / gmail -37.6pp`；去域内掩码三集全跌（`phone -35.0pp`）；`Task-Dropout=0.30` 达倒 U 峰值；Stage 2 0 魔数公式反超 12 魔数旧奖励，去 `KL`/`Aux` 均显著掉点 |
| **板块二：候选池与 `Top-8` 槽位机制** | [`02_pool_and_top8_ablations.md`](results/ablation_package/02_pool_and_top8_ablations.md) | `Hybrid Pool v2`（`skip_seen + card_raw_mix + app_cap=8`）将 OOD `Pool@32` 从 `54.0% → 75.0%`；证伪硬门控 `auth_floor`（负结果）；642 题 `top8_zs_reserve_k∈{0..3}` 扫描 |
| **板块三：Reward Hacking 与零超参 3-Loss RL** | [`03_reward_hacking_and_3loss_rl.md`](results/ablation_package/03_reward_hacking_and_3loss_rl.md) | 离线 7 组将探索槽重复率从 `40.56% → 1.31%`；`test_normal (168)` 六组同口径 `77.4% → 85.1%` |
| **板块四 & 五：`dev57 (64k/40步)` 与执行器对照** | [`04_executor_and_controls.md`](results/ablation_package/04_executor_and_controls.md) | `dev57 (64k/40步)` 三组完赛对照（`0 llm_error`）+ `pilot15` 思考模式 `off/low/high` 消融 |

---

## 3. 精简仓库目录结构

```text
.
├── README.md
├── .env.example
├── appworld_v2/
│   ├── decoupled_dep_model.py              # v4.1 核心模型：冻结双塔锚点 + 运行时反馈 GRU 残差
│   ├── schema.py / dataset.py              # 标准数据结构与返回特征提取
│   ├── llm_client.py                       # 统一代码大模型客户端 (vLLM / llama-server / API)
│   ├── trajectory_logger.py                # 9 文件轨迹规范与 Plackett-Luce 无放回采样
│   ├── retriever_runtime.py / models.py / unified_e2e_model.py  # 运行时与对照基线加载支持
│   ├── data_store/
│   │   ├── 2_splits/appworld_official_train90_dev57.json        # 官方零场景重叠划分
│   │   └── 3_caches/qwen3_emb_0.6b/api_io_schema.json           # 451 API 供需字段与 Role Schema
│   └── scripts/
│       ├── build_structured_io_cache.py    # 构建供需双塔与字段语义向量缓存
│       ├── train_decoupled_dep.py          # v4.1 两阶段训练 + 全套单变量消融开关
│       ├── collect_trajectories.py         # AppWorld 闭环沙盒评测与多策略轨迹采集
│       ├── analyze_paper_results.py        # 统一口径指标、McNemar/Bootstrap 显著性与误差审计
│       └── verify_trajectory_collection_local.py  # 本地零依赖单测
└── results/
    ├── FINAL_3SPLITS_642_REPORT.md         # 642 题三集终局实验报告
    ├── ablation_package/                   # 全部消融实验汇总表 (MD + CSV + 上传清单)
    └── paper_audit/                        # 统一口径审计 JSON/MD 与 Wave 1 完整原始日志
```

---

## 4. 复现步骤

```bash
# 0. 本地零依赖单测（无需 PyTorch 或 API Key）
python3 appworld_v2/scripts/verify_trajectory_collection_local.py

# 1. 构建结构化供需向量缓存（需本地或 HF 下载 Qwen/Qwen3-Embedding-0.6B）
python appworld_v2/scripts/build_structured_io_cache.py

# 2. 两阶段离线训练（Stage 1 Domain-Masked InfoNCE + 30% Task-Dropout -> Stage 2 零超参离线 RL）
python -u appworld_v2/scripts/train_decoupled_dep.py \
  --anchor-type blend --stage1-epochs 4 --stage2-epochs 3 --task-dropout 0.3 \
  --hybrid-zs-k 16 --zs-source card_raw_mix --zs-app-cap 8 --zs-skip-seen \
  --seed 42 --run-name decoupled_dep_gru_v2

# 3. 端到端沙盒闭环评测（示例：test_challenge 全量，需启动本地 Qwen4-35B-A3B 服务）
python -u appworld_v2/scripts/collect_trajectories.py \
  --task-ids "$(paste -sd, "$APPWORLD_ROOT/data/datasets/test_challenge.txt")" \
  --retriever-mode decoupled_dep \
  --init-unified-ckpt appworld_v2/data_store/4_runs/decoupled_dep_gru_v2/best_model.pt \
  --anchor-type blend --hybrid-zs-k 16 --hybrid-zs-source card_raw_mix \
  --hybrid-zs-app-cap 8 --hybrid-zs-skip-seen \
  --provider vllm --model Qwen4-35B-A3B --base-url http://127.0.0.1:18002/v1 \
  --thinking-mode high --temperature 0.0 --max-tokens 4096 --max-steps 40 \
  --prompt-profile qwen4_v1 --workers 4 --resume

# 4. 统一口径指标、显著性与失败归因审计
python3 appworld_v2/scripts/analyze_paper_results.py \
  --runs "<traj_dir_1>,<traj_dir_2>" --error-audit
```
