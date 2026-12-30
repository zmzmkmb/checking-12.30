#!/usr/bin/env python3
"""AppWorld v2 统一论文指标汇总、统计显著性检验与深度误差分解脚本（纯 Python 3 标准库）。

支持功能：
1. --runs dir1,dir2,... : 对任意数量的 9 文件轨迹目录按完全统一口径重算：
   TGC, SGC, UnitPass, cur_cov, reuse_vis, vis_cov, true_miss, explore4_repeat,
   zs_channel_entered_top8, AvgSteps, AvgTokens, AvgLatency, termination_reasons,
   >20步 PASS, 分 App 可见率（含已见/未见 App 分组）, Role 转移矩阵。
2. --subset-file path.txt : 可选按任务子集（如 test_challenge_strat102_s42.txt）同步出表。
3. --compare dirA dirB : 对同题配对运行执行 McNemar 精确双侧检验（TGC）、
   10,000 次 paired bootstrap 95% CI（TGC/UnitPass/vis_cov）与场景级胜负翻转统计。
4. --error-audit : 针对失败任务自动规则归因（检索真漏检 / 鉴权报错 / 参数或分页错 /
   代码异常 / max_steps / llm_error / 断言差一），输出 JSON + Markdown 报告。
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEEN_APPS = {"file_system", "phone", "simple_note", "spotify", "venmo", "api_docs"}
UNSEEN_APPS = {"amazon", "gmail", "todoist", "splitwise"}
TRACKED_APPS = [
    "amazon",
    "gmail",
    "todoist",
    "splitwise",
    "spotify",
    "venmo",
    "api_docs",
    "simple_note",
    "file_system",
    "phone",
]
ROLE_NAMES = ["Auth", "Search_List", "Get_Detail", "Mutate"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def is_supervisor(call: dict[str, Any]) -> bool:
    if call.get("is_supervisor") is True or call.get("app_name") == "supervisor":
        return True
    return str(call.get("tool_id") or "").startswith("supervisor.")


def infer_role(tool_id: str, schema_role_map: dict[str, str] | None = None) -> str:
    if schema_role_map and tool_id in schema_role_map:
        return schema_role_map[tool_id]
    api = tool_id.split(".", 1)[-1].lower()
    if any(k in api for k in ("login", "logout", "signup", "register", "password", "auth", "token", "verify")):
        return "Auth"
    if any(k in api for k in ("search", "list", "show_all", "browse", "find", "filter", "index")):
        return "Search_List"
    if any(k in api for k in ("show_", "get_", "read_", "fetch_", "check_", "count_", "view_")):
        return "Get_Detail"
    return "Mutate"


def load_schema_roles(schema_path: Path | None) -> dict[str, str]:
    if schema_path is None or not schema_path.is_file():
        return {}
    obj = json.loads(schema_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for m in obj.get("apis") or []:
        tid = str(m.get("api_id") or m.get("tool_id") or "")
        role = m.get("role")
        if tid and isinstance(role, str):
            out[tid] = role
        elif tid and isinstance(role, int) and 0 <= role < 4:
            out[tid] = ROLE_NAMES[role]
    return out


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """精确双侧 McNemar 检验（二项分布 p = 0.5）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(0, k + 1):
        log_p = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """返回 (mean_diff, ci_low_95, ci_high_95)。"""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return mean_d, lo, hi


def analyze_run(
    run_dir: Path,
    *,
    subset_ids: set[str] | None = None,
    schema_roles: dict[str, str] | None = None,
    error_audit: bool = False,
) -> dict[str, Any]:
    evals_raw = read_jsonl(run_dir / "evaluation.jsonl")
    eps_raw = read_jsonl(run_dir / "episodes.jsonl")
    steps_raw = read_jsonl(run_dir / "steps.jsonl")
    calls_raw = read_jsonl(run_dir / "api_calls.jsonl")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").is_file() else {}

    # Deduplicate by episode_id (prefer last record)
    evals_by_ep = {str(e["episode_id"]): e for e in evals_raw if "episode_id" in e}
    if subset_ids is not None:
        evals_by_ep = {ep: e for ep, e in evals_by_ep.items() if str(e.get("task_id")) in subset_ids}
    valid_eps = set(evals_by_ep.keys())

    eps_by_ep = {str(e["episode_id"]): e for e in eps_raw if str(e.get("episode_id")) in valid_eps}
    steps_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in steps_raw:
        ep = str(st.get("episode_id"))
        if ep in valid_eps:
            steps_by_ep[ep].append(st)
    calls_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in calls_raw:
        ep = str(c.get("episode_id"))
        if ep in valid_eps:
            calls_by_ep[ep].append(c)

    # Task & scenario metrics
    n_eps = len(evals_by_ep)
    tgc_ok = 0
    up_ok = 0
    up_tot = 0
    total_steps_sum = 0
    total_tokens_sum = 0
    total_latency_sum = 0.0
    gt20_tot = 0
    gt20_ok = 0
    reasons: Counter[str] = Counter()
    scen_flags: dict[str, list[bool]] = defaultdict(list)
    per_task: dict[str, dict[str, Any]] = {}

    # Call-level visibility (deduplicated per (episode_id, step_id, tool_id) AND raw total)
    cur_cov_cnt = 0
    reuse_vis_cnt = 0
    true_miss_cnt = 0
    biz_call_tot = 0
    app_vis: dict[str, list[int]] = {a: [0, 0] for a in TRACKED_APPS}  # [vis, total]
    other_app_vis: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen_app_vis = [0, 0]
    unseen_app_vis = [0, 0]
    role_trans: Counter[tuple[str, str]] = Counter()
    err_by_type: Counter[str] = Counter()

    # Step-level retrieval metrics
    exp4_tot_slots = 0
    exp4_rep_slots = 0
    zs_check_steps = 0
    zs_in_top8_steps = 0
    total_step_cnt = 0
    hybrid_zs_k = int(cfg.get("hybrid_zs_k", 16) or 16)
    anchor_k = int(cfg.get("anchor_k", 4) or 4)
    n_learned = max(0, int(cfg.get("pool_k", 32) or 32) - max(0, hybrid_zs_k))

    failure_cases: list[dict[str, Any]] = []

    for ep_id, ev in sorted(evals_by_ep.items()):
        tid = str(ev.get("task_id") or "")
        sid_scen = str(ev.get("scenario_id") or tid.split("_")[0])
        succ = bool(ev.get("task_success", False))
        p_t = int(ev.get("passed_tests", 0) or 0)
        t_t = int(ev.get("total_tests", 0) or 0)
        n_st = int(ev.get("total_steps", 0) or len(steps_by_ep.get(ep_id, [])))
        toks = int(ev.get("total_tokens", 0) or 0)
        lat = float(ev.get("total_latency", 0.0) or 0.0)
        reason = str(ev.get("termination_reason") or "unknown")

        tgc_ok += int(succ)
        up_ok += p_t
        up_tot += t_t
        total_steps_sum += n_st
        total_tokens_sum += toks
        total_latency_sum += lat
        reasons[reason] += 1
        scen_flags[sid_scen].append(succ)
        if n_st > 20:
            gt20_tot += 1
            gt20_ok += int(succ)

        ep_steps = sorted(steps_by_ep.get(ep_id, []), key=lambda x: int(x.get("step_id", 0)))
        for st in ep_steps:
            total_step_cnt += 1
            prev_ret = set(st.get("previously_retrieved_tools") or [])
            sel = list(st.get("selected_tool_ids") or [])
            exp_sel = sel[anchor_k:]
            for a in exp_sel:
                exp4_tot_slots += 1
                if a in prev_ret:
                    exp4_rep_slots += 1
            cand = list(st.get("candidate_tool_ids") or [])
            if len(cand) > n_learned and exp_sel:
                zs_check_steps += 1
                ch_b = set(cand[n_learned:])
                if any(a in ch_b for a in exp_sel):
                    zs_in_top8_steps += 1

        # Deduplicated business calls per (step, tool_id)
        ep_cur = ep_reuse = ep_miss = ep_biz = 0
        ep_auth_err = ep_param_err = ep_page_err = 0
        ep_missed_tools: list[str] = []
        ep_calls = sorted(calls_by_ep.get(ep_id, []), key=lambda x: (int(x.get("step_id", 0)), int(x.get("call_index", 0))))
        prev_role: str | None = None
        seen_step_tool: set[tuple[int, str]] = set()
        for c in ep_calls:
            if is_supervisor(c):
                continue
            step_i = int(c.get("step_id", 0))
            tool_id = str(c.get("tool_id") or "")
            app = str(c.get("app_name") or tool_id.split(".", 1)[0])
            role = infer_role(tool_id, schema_roles)
            if prev_role is not None:
                role_trans[(prev_role, role)] += 1
            prev_role = role

            if not c.get("success", True):
                et = str(c.get("error_type") or c.get("error_message") or "other")
                etl = et.lower()
                if any(k in etl for k in ("401", "unauth", "token", "login", "auth")):
                    ep_auth_err += 1
                    err_by_type["auth"] += 1
                elif "page_limit" in etl or "paginat" in etl:
                    ep_page_err += 1
                    err_by_type["pagination"] += 1
                else:
                    ep_param_err += 1
                    err_by_type["param_or_other"] += 1

            # App-level visibility over ALL business calls (matches report口径)
            vis_flag = bool(c.get("visible_at_call", False))
            cur_flag = bool(c.get("retrieved_current_step", False))
            if app in app_vis:
                app_vis[app][1] += 1
                app_vis[app][0] += int(vis_flag)
            else:
                other_app_vis[app][1] += 1
                other_app_vis[app][0] += int(vis_flag)
            if app in SEEN_APPS:
                seen_app_vis[1] += 1
                seen_app_vis[0] += int(vis_flag)
            elif app in UNSEEN_APPS:
                unseen_app_vis[1] += 1
                unseen_app_vis[0] += int(vis_flag)

            biz_call_tot += 1
            ep_biz += 1
            if cur_flag:
                cur_cov_cnt += 1
                ep_cur += 1
            elif vis_flag:
                reuse_vis_cnt += 1
                ep_reuse += 1
            else:
                true_miss_cnt += 1
                ep_miss += 1
                if (step_i, tool_id) not in seen_step_tool:
                    ep_missed_tools.append(tool_id)
            seen_step_tool.add((step_i, tool_id))

        per_task[tid] = {
            "scenario_id": sid_scen,
            "task_success": succ,
            "passed_tests": p_t,
            "total_tests": t_t,
            "unit_pass_rate": (p_t / t_t) if t_t > 0 else 0.0,
            "steps": n_st,
            "tokens": toks,
            "latency": lat,
            "vis_cov": ((ep_cur + ep_reuse) / ep_biz) if ep_biz > 0 else 1.0,
            "true_miss": (ep_miss / ep_biz) if ep_biz > 0 else 0.0,
            "reason": reason,
        }

        if error_audit and not succ:
            miss_rate = (ep_miss / ep_biz) if ep_biz > 0 else 0.0
            if reason == "llm_error":
                tag = "llm_error"
            elif reason == "max_steps":
                tag = "max_steps"
            elif miss_rate >= 0.30 or len(set(ep_missed_tools)) >= 3:
                tag = "retrieval_miss"
            elif ep_auth_err > 0:
                tag = "auth_error"
            elif ep_page_err > 0:
                tag = "pagination_error"
            elif t_t > 0 and (t_t - p_t) == 1:
                tag = "off_by_one_assertion"
            elif ep_param_err > 0:
                tag = "param_or_code_error"
            else:
                tag = "logic_or_answer_format"
            failure_cases.append(
                {
                    "task_id": tid,
                    "scenario_id": sid_scen,
                    "tag": tag,
                    "unit_pass": f"{p_t}/{t_t}",
                    "steps": n_st,
                    "reason": reason,
                    "miss_rate": round(miss_rate, 3),
                    "missed_tools": sorted(set(ep_missed_tools))[:8],
                    "auth_err": ep_auth_err,
                    "param_err": ep_param_err,
                }
            )

    sgc_ok = sum(1 for vs in scen_flags.values() if vs and all(vs))
    sgc_tot = len(scen_flags)

    # Convert Role transition counts to row-normalized probabilities
    role_matrix: dict[str, dict[str, float]] = {}
    for r1 in ROLE_NAMES:
        row_tot = sum(role_trans[(r1, r2)] for r2 in ROLE_NAMES)
        role_matrix[r1] = {
            r2: round(role_trans[(r1, r2)] / row_tot, 4) if row_tot > 0 else 0.0
            for r2 in ROLE_NAMES
        }

    app_vis_summary: dict[str, dict[str, Any]] = {}
    for a in TRACKED_APPS:
        v, tot = app_vis[a]
        app_vis_summary[a] = {"vis": v, "total": tot, "rate": (v / tot) if tot > 0 else None, "seen": a in SEEN_APPS}
    for a, (v, tot) in sorted(other_app_vis.items()):
        app_vis_summary[a] = {"vis": v, "total": tot, "rate": (v / tot) if tot > 0 else None, "seen": a in SEEN_APPS}

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "config": {
            "model": cfg.get("model"),
            "thinking_mode": cfg.get("thinking_mode"),
            "max_steps": cfg.get("max_steps"),
            "retriever_mode": cfg.get("retriever_mode"),
            "anchor_type": cfg.get("anchor_type"),
            "hybrid_zs_k": cfg.get("hybrid_zs_k"),
            "hybrid_zs_source": cfg.get("hybrid_zs_source"),
            "hybrid_zs_app_cap": cfg.get("hybrid_zs_app_cap"),
            "hybrid_zs_skip_seen": cfg.get("hybrid_zs_skip_seen"),
            "top8_zs_reserve_k": cfg.get("top8_zs_reserve_k", 0),
        },
        "n_episodes": n_eps,
        "n_scenarios": sgc_tot,
        "tgc_ok": tgc_ok,
        "tgc": (tgc_ok / n_eps) if n_eps else 0.0,
        "sgc_ok": sgc_ok,
        "sgc": (sgc_ok / sgc_tot) if sgc_tot else 0.0,
        "unit_pass_ok": up_ok,
        "unit_pass_tot": up_tot,
        "unit_pass": (up_ok / up_tot) if up_tot else 0.0,
        "cur_cov": (cur_cov_cnt / biz_call_tot) if biz_call_tot else 0.0,
        "reuse_vis": (reuse_vis_cnt / biz_call_tot) if biz_call_tot else 0.0,
        "vis_cov": ((cur_cov_cnt + reuse_vis_cnt) / biz_call_tot) if biz_call_tot else 0.0,
        "true_miss": (true_miss_cnt / biz_call_tot) if biz_call_tot else 0.0,
        "biz_call_tot": biz_call_tot,
        "seen_app_vis": (seen_app_vis[0] / seen_app_vis[1]) if seen_app_vis[1] else None,
        "seen_app_vis_counts": seen_app_vis,
        "unseen_app_vis": (unseen_app_vis[0] / unseen_app_vis[1]) if unseen_app_vis[1] else None,
        "unseen_app_vis_counts": unseen_app_vis,
        "explore4_repeat": (exp4_rep_slots / exp4_tot_slots) if exp4_tot_slots else 0.0,
        "total_steps_logged": total_step_cnt,
        "zs_check_steps": zs_check_steps,
        "zs_in_top8_steps": zs_in_top8_steps,
        "avg_steps": (total_steps_sum / n_eps) if n_eps else 0.0,
        "avg_tokens": (total_tokens_sum / n_eps) if n_eps else 0.0,
        "avg_latency": (total_latency_sum / n_eps) if n_eps else 0.0,
        "gt20_ok": gt20_ok,
        "gt20_tot": gt20_tot,
        "termination_reasons": dict(reasons),
        "error_by_type": dict(err_by_type),
        "app_vis": app_vis_summary,
        "role_transitions": role_matrix,
        "failure_tag_counts": dict(Counter(f["tag"] for f in failure_cases)) if error_audit else {},
        "failure_cases": failure_cases if error_audit else [],
        "per_task": per_task,
    }


def compare_runs(res_a: dict[str, Any], res_b: dict[str, Any], *, n_boot: int = 10000) -> dict[str, Any]:
    """比较 B 相对 A 的配对统计显著性（B - A）。"""
    tasks_a = res_a["per_task"]
    tasks_b = res_b["per_task"]
    common = sorted(set(tasks_a.keys()) & set(tasks_b.keys()))
    wins = losses = both_ok = both_fail = 0
    tgc_diffs, up_diffs, vis_diffs, step_diffs = [], [], [], []
    win_ids, loss_ids = [], []
    for tid in common:
        sa = bool(tasks_a[tid]["task_success"])
        sb = bool(tasks_b[tid]["task_success"])
        if sa and sb:
            both_ok += 1
        elif (not sa) and (not sb):
            both_fail += 1
        elif (not sa) and sb:
            wins += 1
            win_ids.append(tid)
        else:
            losses += 1
            loss_ids.append(tid)
        tgc_diffs.append(float(sb) - float(sa))
        up_diffs.append(float(tasks_b[tid]["unit_pass_rate"]) - float(tasks_a[tid]["unit_pass_rate"]))
        vis_diffs.append(float(tasks_b[tid]["vis_cov"]) - float(tasks_a[tid]["vis_cov"]))
        step_diffs.append(float(tasks_b[tid]["steps"]) - float(tasks_a[tid]["steps"]))

    p_mcnemar = mcnemar_exact_pvalue(wins, losses)
    tgc_m, tgc_lo, tgc_hi = paired_bootstrap_ci(tgc_diffs, n_boot=n_boot)
    up_m, up_lo, up_hi = paired_bootstrap_ci(up_diffs, n_boot=n_boot)
    vis_m, vis_lo, vis_hi = paired_bootstrap_ci(vis_diffs, n_boot=n_boot)
    stp_m, stp_lo, stp_hi = paired_bootstrap_ci(step_diffs, n_boot=n_boot)
    return {
        "ref_a": res_a["run_name"],
        "cand_b": res_b["run_name"],
        "n_paired": len(common),
        "both_pass": both_ok,
        "both_fail": both_fail,
        "b_wins_a_fails": wins,
        "b_fails_a_wins": losses,
        "mcnemar_exact_p": p_mcnemar,
        "tgc_diff_ci95": [tgc_m, tgc_lo, tgc_hi],
        "unit_pass_diff_ci95": [up_m, up_lo, up_hi],
        "vis_cov_diff_ci95": [vis_m, vis_lo, vis_hi],
        "steps_diff_ci95": [stp_m, stp_lo, stp_hi],
        "win_task_ids": win_ids,
        "loss_task_ids": loss_ids,
    }


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def render_markdown(
    results: list[dict[str, Any]],
    comparison: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# AppWorld v2 统一口径论文指标与误差审计报告")
    lines.append("")
    lines.append("## 1. 核心总表（统一从原始 9 文件轨迹重算）")
    lines.append("")
    lines.append("| Run | `max_steps` | n (场景) | TGC | SGC | UnitPass | `cur_cov` | `reuse_vis` | `vis_cov` | `true_miss` | `exp4_rep` | `chB→Top8` | AvgSteps | AvgTokens | AvgLat | `>20步` | `termination_reasons` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        term = ", ".join(f"{k}:{v}" for k, v in sorted(r["termination_reasons"].items()))
        lines.append(
            f"| `{r['run_name']}` | {r['config'].get('max_steps')} | {r['n_episodes']} ({r['n_scenarios']}) | "
            f"**{_pct(r['tgc'])}** ({r['tgc_ok']}/{r['n_episodes']}) | {_pct(r['sgc'])} ({r['sgc_ok']}/{r['n_scenarios']}) | "
            f"{_pct(r['unit_pass'])} ({r['unit_pass_ok']}/{r['unit_pass_tot']}) | "
            f"{_pct(r['cur_cov'])} | {_pct(r['reuse_vis'])} | **{_pct(r['vis_cov'])}** | {_pct(r['true_miss'])} | "
            f"{_pct(r['explore4_repeat'])} | {r['zs_in_top8_steps']}/{r['zs_check_steps']} | "
            f"{r['avg_steps']:.2f} | {r['avg_tokens']:,.0f} | {r['avg_latency']:.1f}s | "
            f"{r['gt20_ok']}/{r['gt20_tot']} | `{term}` |"
        )
    lines.append("")
    lines.append("## 2. 已见 vs 未见 App 及分 App 真实可见率")
    lines.append("")
    hdr = "| App (训练是否已见) | " + " | ".join(f"`{r['run_name']}`" for r in results) + " |"
    sep = "|---|" + "|".join("---:" for _ in results) + "|"
    lines.append(hdr)
    lines.append(sep)
    lines.append(
        "| **已见 6 App 合计** | "
        + " | ".join(f"{_pct(r['seen_app_vis'])} ({r['seen_app_vis_counts'][0]}/{r['seen_app_vis_counts'][1]})" for r in results)
        + " |"
    )
    lines.append(
        "| **未见 4 App 合计** | "
        + " | ".join(
            f"{_pct(r['unseen_app_vis'])} ({r['unseen_app_vis_counts'][0]}/{r['unseen_app_vis_counts'][1]})"
            if r["unseen_app_vis_counts"][1] > 0 else "—"
            for r in results
        )
        + " |"
    )
    all_apps = list(TRACKED_APPS)
    for r in results:
        for a in r["app_vis"]:
            if a not in all_apps:
                all_apps.append(a)
    for a in all_apps:
        tag = "已见" if a in SEEN_APPS else ("未见" if a in UNSEEN_APPS else "其他")
        cells = []
        for r in results:
            info = r["app_vis"].get(a)
            if not info or info["total"] == 0:
                cells.append("—")
            else:
                cells.append(f"{_pct(info['rate'])} ({info['vis']}/{info['total']})")
        lines.append(f"| `{a}` ({tag}) | " + " | ".join(cells) + " |")
    lines.append("")

    if comparison is not None:
        lines.append("## 3. 配对显著性检验（McNemar + Paired Bootstrap 95% CI）")
        lines.append("")
        c = comparison
        t_m, t_lo, t_hi = c["tgc_diff_ci95"]
        u_m, u_lo, u_hi = c["unit_pass_diff_ci95"]
        v_m, v_lo, v_hi = c["vis_cov_diff_ci95"]
        s_m, s_lo, s_hi = c["steps_diff_ci95"]
        lines.append(f"- 对照：`{c['cand_b']}` vs `{c['ref_a']}`（同题配对 `n={c['n_paired']}`）")
        lines.append(f"- 胜负矩阵：共同通过 `{c['both_pass']}` / 共同失败 `{c['both_fail']}` / **B 赢 `{c['b_wins_a_fails']}`** / **B 输 `{c['b_fails_a_wins']}`**")
        lines.append(f"- **McNemar exact p-value**：`{c['mcnemar_exact_p']:.6f}`")
        lines.append(f"- `ΔTGC`：{t_m*100:+.2f}pp (95% CI `[{t_lo*100:+.2f}, {t_hi*100:+.2f}]`pp)")
        lines.append(f"- `ΔUnitPass`：{u_m*100:+.2f}pp (95% CI `[{u_lo*100:+.2f}, {u_hi*100:+.2f}]`pp)")
        lines.append(f"- `Δvis_cov`：{v_m*100:+.2f}pp (95% CI `[{v_lo*100:+.2f}, {v_hi*100:+.2f}]`pp)")
        lines.append(f"- `ΔAvgSteps`：{s_m:+.2f} (95% CI `[{s_lo:+.2f}, {s_hi:+.2f}]`)")
        lines.append("")

    for r in results:
        if not r["failure_tag_counts"]:
            continue
        lines.append(f"## 4. 失败归因审计：`{r['run_name']}`（失败 `{len(r['failure_cases'])}/{r['n_episodes']}` 题）")
        lines.append("")
        lines.append("| 归因类别 | 题目数 | 占比 |")
        lines.append("|---|---:|---:|")
        tot_f = max(1, len(r["failure_cases"]))
        for k, v in sorted(r["failure_tag_counts"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{k}` | {v} | {v / tot_f * 100:.1f}% |")
        lines.append("")
        lines.append("### Role 阶段转移概率（行归一化）")
        lines.append("")
        lines.append("| From \\ To | " + " | ".join(ROLE_NAMES) + " |")
        lines.append("|---|" + "|".join("---:" for _ in ROLE_NAMES) + "|")
        for r1 in ROLE_NAMES:
            lines.append(f"| `{r1}` | " + " | ".join(f"{r['role_transitions'][r1][r2]:.3f}" for r2 in ROLE_NAMES) + " |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Unified metrics, significance & error audit for AppWorld v2.")
    p.add_argument("--runs", type=str, default="", help="Comma-separated trajectory run directories.")
    p.add_argument("--subset-file", type=str, default=None, help="Optional txt file with task IDs (one per line).")
    p.add_argument("--schema-path", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/api_io_schema.json")
    p.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), default=None)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--error-audit", action="store_true", default=False)
    p.add_argument("--out-md", type=str, default=None)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args(argv)

    subset_ids: set[str] | None = None
    if args.subset_file:
        subset_ids = {ln.strip() for ln in Path(args.subset_file).read_text(encoding="utf-8").splitlines() if ln.strip()}

    schema_roles = load_schema_roles(Path(args.schema_path)) if args.schema_path else {}
    run_dirs = [Path(x.strip()) for x in args.runs.split(",") if x.strip()]
    if args.compare:
        for d in args.compare:
            pd = Path(d)
            if pd not in run_dirs:
                run_dirs.append(pd)
    if not run_dirs:
        p.error("Provide --runs and/or --compare")

    results = [analyze_run(d, subset_ids=subset_ids, schema_roles=schema_roles, error_audit=args.error_audit) for d in run_dirs]
    res_by_str = {str(d): r for d, r in zip(run_dirs, results)}

    comp = None
    if args.compare:
        comp = compare_runs(res_by_str[str(Path(args.compare[0]))], res_by_str[str(Path(args.compare[1]))], n_boot=args.n_boot)

    md = render_markdown(results, comp)
    print(md)

    if args.out_md:
        out_p = Path(args.out_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        slim = [{k: v for k, v in r.items() if k != "per_task"} for r in results]
        out_j.write_text(json.dumps({"runs": slim, "comparison": comp}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
