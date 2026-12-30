#!/usr/bin/env python3
"""两阶段训练与三集离线验证脚本：DecoupledDependencyRetriever。

Stage 1: Domain-Masked InfoNCE + 30% Task-Dropout（仅 1 个 Loss，只用已见域内负样本）
Stage 2: 零超参因果边际归因离线 RL（ClipIS + Domain-Masked InfoNCE + KL）
Eval: 在 dev57、test_normal (168)、test_challenge (17, 含 amazon) 上对比 ZeroShot / Stage1 / Stage2。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.decoupled_dep_model import DEP_FEAT_DIM, DecoupledDependencyRetriever  # noqa: E402

SEEN_DOMAIN_APPS = {"file_system", "phone", "simple_note", "spotify", "venmo", "api_docs"}

DEP_GROUP_INDICES: dict[str, list[int]] = {
    "io": [1, 2, 3],
    "sticky": [4, 5],
    "err": [6, 7],
    "role": [8, 9, 10, 11],
    "online": [12, 13, 14, 15],
    "login": [16, 17],
    "all": list(range(1, DEP_FEAT_DIM)),
}


def apply_dep_group_ablation(dep_feats: np.ndarray, groups: list[str] | None) -> np.ndarray:
    """将指定分组的跨 App 依赖特征置零，用于单变量消融。"""
    if not groups:
        return dep_feats
    out = dep_feats.copy()
    for raw_g in groups:
        g = raw_g.strip().lower()
        if not g:
            continue
        if g not in DEP_GROUP_INDICES:
            raise ValueError(f"Unsupported dep group={g!r}; expected one of {sorted(DEP_GROUP_INDICES)}")
        cols = [c for c in DEP_GROUP_INDICES[g] if c < out.shape[1]]
        if cols:
            out[:, cols] = 0.0
    return out


def encode_md5_field_hash(fields: set[str] | list[str], emb_dim: int = 1024, num_buckets: int = 64) -> np.ndarray:
    """复现旧版 64 桶 MD5 字段哈希（零填充至 emb_dim），供等参消融对照。"""
    vec = np.zeros((emb_dim,), dtype=np.float32)
    for f in fields:
        s = str(f).strip()
        if not s:
            continue
        b = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % num_buckets
        vec[b] += 1.0
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 1e-8 else vec


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _is_supervisor(c: dict[str, Any]) -> bool:
    if c.get("is_supervisor") is True or c.get("app_name") == "supervisor":
        return True
    return str(c.get("tool_id") or "").startswith("supervisor.")


class StructuredCache:
    """加载 embeddings_structured_io.npz 与 api_io_schema.json，提供零样本与 I/O 特征计算。"""

    def __init__(self, npz_path: Path, schema_path: Path, anchor_type: str = "blend") -> None:
        npz = np.load(npz_path)
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

        self.api_ids: list[str] = [str(x) for x in npz["api_ids"].tolist()]
        self.api_id_to_idx: dict[str, int] = {a: i for i, a in enumerate(self.api_ids)}
        self.task_ids: list[str] = [str(x) for x in npz["task_ids"].tolist()]
        self.task_id_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.task_ids)}

        raw_v = npz["api_raw_vecs"].astype(np.float32)
        card_v = npz["api_card_vecs"].astype(np.float32)
        self.api_raw_np = raw_v / np.maximum(1e-8, np.linalg.norm(raw_v, axis=1, keepdims=True))
        self.api_card_np = card_v / np.maximum(1e-8, np.linalg.norm(card_v, axis=1, keepdims=True))
        blend_v = self.api_raw_np + self.api_card_np
        self.api_blend_np = blend_v / np.maximum(1e-8, np.linalg.norm(blend_v, axis=1, keepdims=True))
        if anchor_type == "raw":
            self.api_anchor_np = self.api_raw_np
        elif anchor_type == "card":
            self.api_anchor_np = self.api_card_np
        else:
            self.api_anchor_np = self.api_blend_np

        tv = npz["task_vecs"].astype(np.float32)
        self.task_vecs_np = tv / np.maximum(1e-8, np.linalg.norm(tv, axis=1, keepdims=True))

        in_v = npz["api_in_vecs"].astype(np.float32)
        self.api_in_np = in_v / np.maximum(1e-8, np.linalg.norm(in_v, axis=1, keepdims=True))
        self.api_role_np = npz["api_role_onehot"].astype(np.float32)

        self.field_vocab: list[str] = [str(x) for x in npz["field_vocab"].tolist()]
        self.field_to_idx: dict[str, int] = {f: i for i, f in enumerate(self.field_vocab)}
        self.field_vecs_np = npz["field_vecs"].astype(np.float32)

        self.api_meta: list[dict[str, Any]] = schema["apis"]
        self.api_apps: list[str] = [str(m["app"]) for m in self.api_meta]
        self.api_req_sets: list[set[str]] = [set(m["req_params"]) for m in self.api_meta]
        self.api_all_sets: list[set[str]] = [set(m["all_params"]) for m in self.api_meta]
        self.seen_domain_mask = np.array(
            [app in SEEN_DOMAIN_APPS for app in self.api_apps], dtype=bool
        )
        self.seen_domain_indices = np.where(self.seen_domain_mask)[0].tolist()

        # Torch tensors on CPU (moved to device in trainer)
        self.api_anchor_t = torch.from_numpy(self.api_anchor_np)
        self.api_in_t = torch.from_numpy(self.api_in_np)
        self.api_role_t = torch.from_numpy(self.api_role_np)

    def pool_fields_vec(self, fields: set[str] | list[str]) -> np.ndarray:
        idxs = [self.field_to_idx[f] for f in fields if f in self.field_to_idx]
        if not idxs:
            return np.zeros((self.api_anchor_np.shape[1],), dtype=np.float32)
        v = self.field_vecs_np[idxs].mean(axis=0)
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32) if n > 1e-8 else np.zeros_like(v)

    def extract_history_and_state(
        self,
        history: list[dict[str, Any]],
        *,
        disable_ret_fields: bool = False,
        use_md5_ret_hash: bool = False,
    ) -> dict[str, Any]:
        recent = history[-64:]
        h_api_idxs: list[int] = []
        h_roles: list[np.ndarray] = []
        h_runtimes: list[np.ndarray] = []
        h_ret_vecs: list[np.ndarray] = []

        unlocked_fields: set[str] = set()
        called_apps: set[str] = set()
        logged_in_apps: set[str] = set()
        last_app: str | None = None
        last_auth_err = False
        last_param_err = False
        last_empty = False

        for ev in recent:
            aid = str(ev.get("api_id") or "")
            if aid not in self.api_id_to_idx:
                continue
            aidx = self.api_id_to_idx[aid]
            app = self.api_apps[aidx]
            role_oh = self.api_role_np[aidx]
            rf = ev.get("return_features") or {}
            succ = bool(rf.get("success", True))
            err_t = str(rf.get("error_type") or "").lower()
            is_auth_e = (not succ) and any(k in err_t for k in ("401", "unauth", "token", "login", "auth"))
            is_param_e = (not succ) and (not is_auth_e)
            is_emp = bool(rf.get("is_empty", False))
            has_pag = bool(rf.get("has_pagination", False))
            cnt = float(math.log1p(max(0, int(rf.get("item_count", 0)))))

            fields = [str(f) for f in (rf.get("actual_return_fields") or [])]
            if succ and fields:
                unlocked_fields.update(fields)
            # 判定 App 已登录：成功调用 login/auth 接口，或成功执行任意非 Auth 业务接口，但若后续又报鉴权错误则清除
            if succ:
                if role_oh[0] > 0.5 and any(k in aid.lower() for k in ("login", "signup", "register", "verify", "token")):
                    logged_in_apps.add(app)
                elif role_oh[0] < 0.5 or "access_token" in fields:
                    logged_in_apps.add(app)
            elif is_auth_e:
                logged_in_apps.discard(app)
            called_apps.add(app)
            last_app = app
            last_auth_err = is_auth_e
            last_param_err = is_param_e
            last_empty = is_emp

            h_api_idxs.append(aidx)
            h_roles.append(role_oh)
            h_runtimes.append(
                np.array(
                    [1.0 if succ else 0.0, 1.0 if is_auth_e else 0.0, 1.0 if is_param_e else 0.0, 1.0 if is_emp else 0.0, 1.0 if has_pag else 0.0, cnt],
                    dtype=np.float32,
                )
            )
            if disable_ret_fields:
                ret_vec = np.zeros((self.api_anchor_np.shape[1],), dtype=np.float32)
            elif use_md5_ret_hash:
                ret_vec = encode_md5_field_hash(fields, emb_dim=self.api_anchor_np.shape[1])
            else:
                ret_vec = self.pool_fields_vec(fields)
            h_ret_vecs.append(ret_vec)

        unlocked_vec = self.pool_fields_vec(unlocked_fields)
        return {
            "h_api_idxs": h_api_idxs,
            "h_roles": np.stack(h_roles, axis=0) if h_roles else np.zeros((0, 4), dtype=np.float32),
            "h_runtimes": np.stack(h_runtimes, axis=0) if h_runtimes else np.zeros((0, 6), dtype=np.float32),
            "h_ret_vecs": np.stack(h_ret_vecs, axis=0) if h_ret_vecs else np.zeros((0, 1024), dtype=np.float32),
            "unlocked_fields": unlocked_fields,
            "unlocked_vec": unlocked_vec,
            "called_apps": called_apps,
            "logged_in_apps": logged_in_apps,
            "last_app": last_app,
            "last_auth_err": last_auth_err,
            "last_param_err": last_param_err,
            "last_empty": last_empty,
        }

    def build_dep_features(
        self,
        cand_indices: list[int],
        zs_scores_cand: np.ndarray,
        hstate: dict[str, Any],
        state_features: dict[str, Any],
        prev_ret_set: set[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """构建 [C, 18] 跨 App 通用依赖交互特征与 [C] seen_mask。"""
        c_len = len(cand_indices)
        feats = np.zeros((c_len, DEP_FEAT_DIM), dtype=np.float32)
        seen_mask = np.zeros((c_len,), dtype=np.float32)

        unlocked = hstate["unlocked_fields"]
        unlocked_vec = hstate["unlocked_vec"]
        io_cos_all = self.api_in_np[cand_indices] @ unlocked_vec

        seen_counts = dict(state_features.get("seen_counts") or {})
        called_counts = dict(state_features.get("called_counts") or {})
        last_failed = dict(state_features.get("last_failed") or {})
        last_app = hstate["last_app"]
        called_apps = hstate["called_apps"]
        logged_in_apps = hstate.get("logged_in_apps") or set()
        last_auth_err = hstate["last_auth_err"]
        last_param_err = hstate["last_param_err"]
        last_empty = hstate["last_empty"]

        for j, aidx in enumerate(cand_indices):
            aid = self.api_ids[aidx]
            app = self.api_apps[aidx]
            req_s = self.api_req_sets[aidx]
            all_s = self.api_all_sets[aidx]
            role_oh = self.api_role_np[aidx]

            req_hit = (len(req_s & unlocked) / len(req_s)) if req_s else 0.0
            all_hit = (len(all_s & unlocked) / len(all_s)) if all_s else 0.0
            same_last = 1.0 if (last_app is not None and app == last_app) else 0.0
            same_any = 1.0 if (app in called_apps) else 0.0
            is_logged_in = 1.0 if (app in logged_in_apps) else 0.0
            err_auth = 1.0 if (last_auth_err and same_last > 0 and role_oh[0] > 0.5) else 0.0
            err_search = 1.0 if ((last_param_err or last_empty) and same_last > 0 and (role_oh[1] > 0.5 or role_oh[2] > 0.5)) else 0.0

            sc = int(seen_counts.get(aid, 1 if aid in prev_ret_set else 0))
            cc = int(called_counts.get(aid, 0))
            lf = 1.0 if last_failed.get(aid, False) else 0.0

            feats[j, 0] = float(zs_scores_cand[j]) / 20.0
            feats[j, 1] = float(req_hit)
            feats[j, 2] = float(all_hit)
            feats[j, 3] = float(io_cos_all[j])
            feats[j, 4] = same_last
            feats[j, 5] = same_any
            feats[j, 6] = err_auth
            feats[j, 7] = err_search
            feats[j, 8:12] = role_oh
            feats[j, 12] = min(1.0, sc / 3.0)
            feats[j, 13] = 1.0 if sc == 0 else 0.0
            feats[j, 14] = min(1.0, cc / 3.0)
            feats[j, 15] = lf
            feats[j, 16] = is_logged_in
            feats[j, 17] = 1.0 if (role_oh[0] > 0.5 and is_logged_in < 0.5) else 0.0
            seen_mask[j] = 1.0 if sc > 0 else 0.0

        return feats, seen_mask


def build_hybrid_pool_indices(
    learned_order: list[int],
    zs_card_scores: np.ndarray,
    zs_raw_scores: np.ndarray,
    api_ids: list[str],
    api_apps: list[str],
    prev_ret_set: set[str],
    *,
    k_pool: int = 32,
    hybrid_zs_k: int = 16,
    zs_source: str = "card_raw_mix",
    zs_app_cap: int = 8,
    zs_skip_seen: bool = True,
) -> list[int]:
    """构建双通道保底 Hybrid Pool（离线训练评测与在线沙盒推理共用同一实现）。

    修复 v1 三大隐患：
    1. 通道 B 严格跳过 prev_ret_set 已见工具（避免第 1~20 步重复塞旧工具霸榜）；
    2. 通道 B 支持 card_raw_mix（一半 card + 一半 raw 交错）或 blend，兼顾 amazon 与 phone.login；
    3. 通道 B 支持 per-App 席位上限 zs_app_cap，硬保辅 App（gmail/phone/venmo）进池子。
    不足 k_pool 时依次放宽 app_cap、放宽 skip_seen 回退补齐。
    """
    n_learned = max(0, k_pool - max(0, hybrid_zs_k))
    pool_idx: list[int] = list(learned_order[:n_learned])
    pool_set: set[int] = set(pool_idx)
    if len(pool_idx) >= k_pool:
        return pool_idx[:k_pool]

    card_ord = np.argsort(-zs_card_scores, kind="stable").tolist()
    raw_ord = np.argsort(-zs_raw_scores, kind="stable").tolist()
    if zs_source == "card":
        zs_seq = card_ord
    elif zs_source == "raw":
        zs_seq = raw_ord
    elif zs_source == "blend":
        blend_sc = zs_card_scores + zs_raw_scores
        zs_seq = np.argsort(-blend_sc, kind="stable").tolist()
    elif zs_source == "card_raw_mix":
        zs_seq = []
        seen_seq: set[int] = set()
        for ci, ri in zip(card_ord, raw_ord):
            if ci not in seen_seq:
                zs_seq.append(ci)
                seen_seq.add(ci)
            if ri not in seen_seq:
                zs_seq.append(ri)
                seen_seq.add(ri)
    else:
        raise ValueError(f"Unsupported zs_source={zs_source!r}")

    app_cnt: Counter[str] = Counter()
    eff_cap = zs_app_cap if (zs_app_cap and zs_app_cap > 0) else k_pool

    # Pass 1: 严格遵守 skip_seen + app_cap
    for zi in zs_seq:
        if len(pool_idx) >= k_pool:
            break
        if zi in pool_set:
            continue
        if zs_skip_seen and api_ids[zi] in prev_ret_set:
            continue
        ap = api_apps[zi]
        if app_cnt[ap] >= eff_cap:
            continue
        pool_idx.append(int(zi))
        pool_set.add(int(zi))
        app_cnt[ap] += 1

    # Pass 2: 放宽 app_cap，仍尽量跳过已见工具
    if len(pool_idx) < k_pool and zs_skip_seen:
        for zi in zs_seq:
            if len(pool_idx) >= k_pool:
                break
            if zi in pool_set or api_ids[zi] in prev_ret_set:
                continue
            pool_idx.append(int(zi))
            pool_set.add(int(zi))

    # Pass 3: 若仍不足 k_pool，放宽一切约束补齐
    if len(pool_idx) < k_pool:
        for zi in zs_seq:
            if len(pool_idx) >= k_pool:
                break
            if zi not in pool_set:
                pool_idx.append(int(zi))
                pool_set.add(int(zi))

    return pool_idx[:k_pool]


def load_step_samples(
    traj_dirs: list[Path],
    cache: StructuredCache,
    *,
    gamma: float = 0.95,
    zs_scale: float = 20.0,
    disable_ret_fields: bool = False,
    use_md5_ret_hash: bool = False,
    stage2_reward_mode: str = "marginal_zero_hp",
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen_eps: set[str] = set()

    for tdir in traj_dirs:
        evals = {str(e["episode_id"]): e for e in _read_jsonl(tdir / "evaluation.jsonl") if "episode_id" in e}
        steps_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for st in _read_jsonl(tdir / "steps.jsonl"):
            if "episode_id" in st:
                steps_by_ep[str(st["episode_id"])].append(st)
        calls_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in _read_jsonl(tdir / "api_calls.jsonl"):
            if "episode_id" in c:
                calls_by_ep[str(c["episode_id"])].append(c)

        for ep_id, ev in evals.items():
            if ep_id in seen_eps or ev.get("termination_reason") == "llm_error":
                continue
            seen_eps.add(ep_id)
            ep_steps = sorted(steps_by_ep.get(ep_id, []), key=lambda s: int(s["step_id"]))
            if not ep_steps:
                continue
            tid = str(ev.get("task_id") or ep_steps[0].get("task_id") or "")
            if tid not in cache.task_id_to_idx:
                continue
            tidx = cache.task_id_to_idx[tid]
            zs_all_np = (cache.task_vecs_np[tidx] @ cache.api_anchor_np.T) * zs_scale
            zs_card_np = (cache.task_vecs_np[tidx] @ cache.api_card_np.T) * zs_scale
            zs_raw_np = (cache.task_vecs_np[tidx] @ cache.api_raw_np.T) * zs_scale

            ep_calls = calls_by_ep.get(ep_id, [])
            last_ok_step: dict[str, int] = {}
            calls_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for c in ep_calls:
                sid = int(c["step_id"])
                calls_by_step[sid].append(c)
                if not _is_supervisor(c) and c.get("success"):
                    a = str(c["tool_id"])
                    if sid > last_ok_step.get(a, -1):
                        last_ok_step[a] = sid

            n_steps = len(ep_steps)
            total_steps = max(1, int(ev.get("total_steps") or n_steps))
            task_success = bool(ev.get("task_success", False))
            passed_tests = int(ev.get("passed_tests", 0))
            total_tests = max(1, int(ev.get("total_tests", 1)))
            r_term = float(gamma ** max(0, total_steps - 1)) * 0.5 * (
                (1.0 if task_success else 0.0) + (passed_tests / total_tests)
            )
            strategy_name = str(ev.get("strategy_name") or "greedy")

            for pos, st in enumerate(ep_steps):
                sid = int(st["step_id"])
                prev_ret_set = set(st.get("previously_retrieved_tools") or [])
                selected = list(st.get("selected_tool_ids") or [])
                vis_after = set(st.get("visible_tools") or prev_ret_set) | set(selected)
                hstate = cache.extract_history_and_state(
                    list(st.get("history") or []),
                    disable_ret_fields=disable_ret_fields,
                    use_md5_ret_hash=use_md5_ret_hash,
                )

                # Positives: unseen tools used successfully at or after this step (or called at this step)
                step_calls = [c for c in calls_by_step.get(sid, []) if not _is_supervisor(c)]
                novel_needed_now = sorted(
                    {str(c["tool_id"]) for c in step_calls if str(c["tool_id"]) not in prev_ret_set and str(c["tool_id"]) in cache.api_id_to_idx}
                )
                all_needed_now = sorted(
                    {str(c["tool_id"]) for c in step_calls if str(c["tool_id"]) in cache.api_id_to_idx}
                )
                novel_ok_future = [
                    cache.api_id_to_idx[a]
                    for a, last_s in last_ok_step.items()
                    if last_s >= sid and a not in prev_ret_set and a in cache.api_id_to_idx
                ]
                # For RL marginal_zero_hp
                disc = float(gamma ** (n_steps - 1 - pos))
                if step_calls:
                    n_vis = sum(1 for c in step_calls if c.get("visible_at_call") is True or str(c["tool_id"]) in vis_after)
                    c_t = float(n_vis) / float(len(step_calls))
                else:
                    c_t = 1.0

                exp_tools = selected[4:]
                slot_rewards: list[float] = []
                for a in exp_tools:
                    nu = 0.0 if (a in prev_ret_set) else 1.0
                    u = 1.0 if (last_ok_step.get(a, -1) >= sid) else 0.0
                    if stage2_reward_mode == "marginal_zero_hp":
                        r_val = float(c_t * nu * (u + disc * r_term) - (1.0 - nu))
                    elif stage2_reward_mode == "no_novelty":
                        # 复现 Reward Hacking：不区分首次发现与重复旧工具
                        r_val = float(c_t * (u + disc * r_term))
                    elif stage2_reward_mode == "v2_legacy":
                        called_any = any(str(c["tool_id"]) == a for c in ep_calls if int(c["step_id"]) >= sid and not _is_supervisor(c))
                        if nu < 0.5:
                            r_val = -0.35
                        elif u > 0.5:
                            r_val = float(1.5 + disc * r_term)
                        elif called_any:
                            r_val = float(0.25 + 0.5 * disc * r_term)
                        else:
                            r_val = -0.30
                    else:
                        raise ValueError(f"Unsupported stage2_reward_mode={stage2_reward_mode!r}")
                    slot_rewards.append(r_val)

                samples.append(
                    {
                        "task_id": tid,
                        "step_id": sid,
                        "strategy_name": strategy_name,
                        "is_stochastic": strategy_name == "guided_sampling",
                        "zs_all_np": zs_all_np.astype(np.float32),
                        "zs_card_np": zs_card_np.astype(np.float32),
                        "zs_raw_np": zs_raw_np.astype(np.float32),
                        "hstate": hstate,
                        "state_features": st.get("state_features") or {},
                        "prev_ret_set": prev_ret_set,
                        "selected_tools": selected,
                        "novel_ok_future": novel_ok_future,
                        "novel_needed_now": novel_needed_now,
                        "all_needed_now": all_needed_now,
                        "slot_rewards": slot_rewards,
                        "action_masks": st.get("action_mask"),
                        "old_log_probs": st.get("action_log_probs"),
                        "explore_chosen_tools": exp_tools,
                        "rem_apis": list(st.get("explore_candidate_tool_ids") or []),
                    }
                )
    return samples


def _encode_h_tensor(model: DecoupledDependencyRetriever, cache: StructuredCache, s: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    hs = s["hstate"]
    h_idxs = hs["h_api_idxs"]
    hl = len(h_idxs)
    hist_lens = torch.tensor([hl], dtype=torch.long, device=device)
    if hl == 0:
        h_api = torch.zeros((1, 0, cache.api_anchor_np.shape[1]), dtype=torch.float32, device=device)
        h_role = torch.zeros((1, 0, 4), dtype=torch.float32, device=device)
        h_rt = torch.zeros((1, 0, 6), dtype=torch.float32, device=device)
        h_ret = torch.zeros((1, 0, 1024), dtype=torch.float32, device=device)
    else:
        h_api = cache.api_anchor_t[h_idxs].unsqueeze(0).to(device)
        h_role = torch.from_numpy(hs["h_roles"]).unsqueeze(0).to(device)
        h_rt = torch.from_numpy(hs["h_runtimes"]).unsqueeze(0).to(device)
        h_ret = torch.from_numpy(hs["h_ret_vecs"]).unsqueeze(0).to(device)
    h_t = model.encode_history(h_api, h_role, h_rt, h_ret, hist_lens)
    return h_t, hist_lens


@torch.no_grad()
def evaluate_dataset(
    model: DecoupledDependencyRetriever | None,
    samples: list[dict[str, Any]],
    cache: StructuredCache,
    device: torch.device,
    *,
    hybrid_zs_k: int = 16,
    zs_source: str = "card_raw_mix",
    zs_app_cap: int = 8,
    zs_skip_seen: bool = True,
    top8_zs_reserve_k: int = 0,
    seen_penalty: float = 5.0,
    ablate_dep_groups: list[str] | None = None,
) -> dict[str, float]:
    """在多步真实轨迹上评估 Pure ZeroShot / Hybrid Pool v2 下的 Top-8/Top-32 分 App 召回及 Auth ΔS。"""
    if model is not None:
        model.eval()
    all_451 = list(range(len(cache.api_ids)))

    novel_r8, novel_r32, rep_rates = [], [], []
    app_r8: dict[str, list[float]] = {"amazon": [], "gmail": [], "phone": [], "login": []}
    app_r32: dict[str, list[float]] = {"amazon": [], "gmail": [], "phone": [], "login": []}
    auth_delta_unlogged: list[float] = []
    auth_delta_logged: list[float] = []

    proj_anc_np = None
    if model is not None and getattr(model, "trainable_api_proj", False):
        proj_anc_np = F.normalize(model.anchor_proj(cache.api_anchor_t.to(device)), p=2, dim=-1).cpu().numpy()

    for s in samples:
        if proj_anc_np is not None and "task_vec_np" in s:
            zs_all = (s["task_vec_np"] @ proj_anc_np.T) * float(model.zs_scale)
        else:
            zs_all = s["zs_all_np"]
        zs_card = s.get("zs_card_np", zs_all)
        zs_raw = s.get("zs_raw_np", zs_all)
        prev_ret = s["prev_ret_set"]

        if model is None:
            scores = zs_all - float(seen_penalty) * np.array([1.0 if a in prev_ret else 0.0 for a in cache.api_ids], dtype=np.float32)
            order = np.argsort(-scores, kind="stable").tolist()
            top8 = [cache.api_ids[i] for i in order[:8]]
            pool32 = [cache.api_ids[i] for i in order[:32]]
            exp4 = top8[4:]
        else:
            h_t, hist_lens = _encode_h_tensor(model, cache, s, device)
            dep_np, seen_np = cache.build_dep_features(all_451, zs_all, s["hstate"], s["state_features"], prev_ret)
            if ablate_dep_groups:
                dep_np = apply_dep_group_ablation(dep_np, ablate_dep_groups)
            zs_t = torch.from_numpy(zs_all).unsqueeze(0).to(device)
            anc_t = cache.api_anchor_t.unsqueeze(0).to(device)
            in_t = cache.api_in_t.unsqueeze(0).to(device)
            dep_t = torch.from_numpy(dep_np).unsqueeze(0).to(device)
            seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(device)
            tot_logits, _, delta_t = model.score_candidates(h_t, hist_lens, zs_t, anc_t, in_t, dep_t, seen_t)
            scores = tot_logits.squeeze(0).cpu().numpy()
            deltas = delta_t.squeeze(0).cpu().numpy()

            if int(hist_lens.item()) > 0:
                logged_apps = s["hstate"].get("logged_in_apps") or set()
                for i in all_451:
                    if cache.api_role_np[i, 0] > 0.5:
                        if cache.api_apps[i] in logged_apps:
                            auth_delta_logged.append(float(deltas[i]))
                        else:
                            auth_delta_unlogged.append(float(deltas[i]))

            learned_order = np.argsort(-scores, kind="stable").tolist()
            pool_idx = build_hybrid_pool_indices(
                learned_order,
                zs_card,
                zs_raw,
                cache.api_ids,
                cache.api_apps,
                prev_ret,
                k_pool=32,
                hybrid_zs_k=hybrid_zs_k,
                zs_source=zs_source,
                zs_app_cap=zs_app_cap,
                zs_skip_seen=zs_skip_seen,
            )
            pool32 = [cache.api_ids[i] for i in pool_idx]

            # Anchor-4 from top learned + Explore-4 (支持 top8_zs_reserve_k 强制从通道 B 预留)
            anc4_idx = learned_order[:4]
            anc4_set = set(anc4_idx)
            if top8_zs_reserve_k > 0:
                n_learned = max(0, len(pool_idx) - max(0, hybrid_zs_k))
                learned_rem = [i for i in pool_idx[:n_learned] if i not in anc4_set]
                zs_rem = [i for i in pool_idx[n_learned:] if i not in anc4_set]
                rk = min(int(top8_zs_reserve_k), 4, len(zs_rem))
                learned_ek = 4 - rk
                learned_exp = sorted(learned_rem, key=lambda i: -float(scores[i]))[:learned_ek]
                chosen_set = anc4_set | set(learned_exp)
                zs_exp: list[int] = []
                for zi in zs_rem:
                    if len(zs_exp) >= rk:
                        break
                    if zi not in chosen_set:
                        zs_exp.append(zi)
                        chosen_set.add(zi)
                exp4_idx = learned_exp + zs_exp
                if len(exp4_idx) < 4:
                    for i in sorted([x for x in pool_idx if x not in chosen_set], key=lambda x: -float(scores[x])):
                        if len(exp4_idx) >= 4:
                            break
                        exp4_idx.append(i)
                        chosen_set.add(i)
            else:
                rem_idx = [i for i in pool_idx if i not in anc4_set]
                exp4_idx = sorted(rem_idx, key=lambda i: -float(scores[i]))[:4]
            top8 = [cache.api_ids[i] for i in anc4_idx + exp4_idx]
            exp4 = [cache.api_ids[i] for i in exp4_idx]

        if exp4:
            rep_rates.append(sum(1 for a in exp4 if a in prev_ret) / len(exp4))

        needed = s["novel_needed_now"]
        if needed:
            s8, s32 = set(top8), set(pool32)
            novel_r8.append(sum(1 for a in needed if a in s8) / len(needed))
            novel_r32.append(sum(1 for a in needed if a in s32) / len(needed))

            for tag, pred in (
                ("amazon", lambda x: x.startswith("amazon.")),
                ("gmail", lambda x: x.startswith("gmail.")),
                ("phone", lambda x: x.startswith("phone.")),
                ("login", lambda x: x.endswith(".login")),
            ):
                sub = [a for a in needed if pred(a)]
                if sub:
                    app_r8[tag].append(sum(1 for a in sub if a in s8) / len(sub))
                    app_r32[tag].append(sum(1 for a in sub if a in s32) / len(sub))

    return {
        "novel_r8": float(np.mean(novel_r8)) if novel_r8 else 0.0,
        "novel_r32": float(np.mean(novel_r32)) if novel_r32 else 0.0,
        "repeat": float(np.mean(rep_rates)) if rep_rates else 0.0,
        "amazon_r8": float(np.mean(app_r8["amazon"])) if app_r8["amazon"] else -1.0,
        "amazon_r32": float(np.mean(app_r32["amazon"])) if app_r32["amazon"] else -1.0,
        "gmail_r32": float(np.mean(app_r32["gmail"])) if app_r32["gmail"] else -1.0,
        "phone_r32": float(np.mean(app_r32["phone"])) if app_r32["phone"] else -1.0,
        "login_r32": float(np.mean(app_r32["login"])) if app_r32["login"] else -1.0,
        "auth_d_unlog": float(np.mean(auth_delta_unlogged)) if auth_delta_unlogged else 0.0,
        "auth_d_log": float(np.mean(auth_delta_logged)) if auth_delta_logged else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traj-dirs", type=str, default="trajectories/qwen4-35b-a3b/train270_qwen4_high_phase2_guided,trajectories/qwen4-35b-a3b/train180_extra_qwen4_high_phase2_guided")
    p.add_argument("--dev-dir", type=str, default="trajectories/qwen4-35b-a3b/dev57_qwen4_high_phase2_guided")
    p.add_argument("--tn-dir", type=str, default="trajectories/qwen4-35b-a3b/test_normal_qwen4_high_offline_3loss_e2e_zerohp_kl1")
    p.add_argument("--tc-dir", type=str, default="trajectories/qwen4-35b-a3b/tc102_qwen4_high_offline_3loss_e2e_zerohp_kl1")
    p.add_argument("--npz-path", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/embeddings_structured_io.npz")
    p.add_argument("--schema-path", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/api_io_schema.json")
    p.add_argument("--anchor-type", type=str, choices=["raw", "card", "blend"], default="blend")
    p.add_argument("--run-name", type=str, default="decoupled_dep_gru_v1")
    p.add_argument("--stage1-epochs", type=int, default=4)
    p.add_argument("--stage2-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--task-dropout", type=float, default=0.3)
    p.add_argument("--hybrid-zs-k", type=int, default=16)
    p.add_argument("--zs-source", type=str, choices=["card", "raw", "blend", "card_raw_mix"], default="card_raw_mix")
    p.add_argument("--zs-app-cap", type=int, default=8)
    p.add_argument("--zs-skip-seen", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--top8-zs-reserve-k", type=int, default=0)
    p.add_argument("--seen-penalty", type=float, default=5.0)
    p.add_argument("--backbone", type=str, choices=["gru", "mlp", "transformer"], default="gru")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--disable-domain-mask", action="store_true", default=False)
    p.add_argument("--ablate-dep-groups", type=str, default="", help="Comma-separated: io,sticky,err,role,online,login,all")
    p.add_argument("--disable-ret-fields", action="store_true", default=False)
    p.add_argument("--use-md5-ret-hash", action="store_true", default=False)
    p.add_argument("--disable-api-in", action="store_true", default=False)
    p.add_argument("--disable-t0-gate", action="store_true", default=False)
    p.add_argument("--trainable-api-proj", action="store_true", default=False)
    p.add_argument("--stage2-reward-mode", type=str, choices=["marginal_zero_hp", "no_novelty", "v2_legacy"], default="marginal_zero_hp")
    p.add_argument("--stage2-adv-norm", type=str, choices=["task", "global", "step"], default="task")
    p.add_argument("--stage2-kl-coef", type=float, default=0.2)
    p.add_argument("--stage2-aux-coef", type=float, default=0.5)
    p.add_argument("--stage2-gamma", type=float, default=0.95)
    p.add_argument("--stage2-no-clip", action="store_true", default=False)
    p.add_argument("--eval-only", action="store_true", default=False)
    p.add_argument("--init-ckpt", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    ablate_groups = [g.strip() for g in args.ablate_dep_groups.split(",") if g.strip()]
    cache = StructuredCache(Path(args.npz_path), Path(args.schema_path), anchor_type=args.anchor_type)

    load_kw = dict(
        gamma=args.stage2_gamma,
        disable_ret_fields=args.disable_ret_fields,
        use_md5_ret_hash=args.use_md5_ret_hash,
        stage2_reward_mode=args.stage2_reward_mode,
    )
    print("[DecoupledDep] Loading train/eval trajectories ...", flush=True)
    train_samples = [] if args.eval_only else load_step_samples([Path(x.strip()) for x in args.traj_dirs.split(",") if x.strip()], cache, **load_kw)
    dev_samples = load_step_samples([Path(args.dev_dir)], cache, **load_kw)
    tn_samples = load_step_samples([Path(args.tn_dir)], cache, **load_kw)
    tc_samples = load_step_samples([Path(x.strip()) for x in args.tc_dir.split(",") if x.strip()], cache, **load_kw)
    print(f"[DecoupledDep] Loaded steps: train={len(train_samples)}, dev57={len(dev_samples)}, test_normal={len(tn_samples)}, tc={len(tc_samples)}", flush=True)

    eval_kw = dict(
        hybrid_zs_k=args.hybrid_zs_k,
        zs_source=args.zs_source,
        zs_app_cap=args.zs_app_cap,
        zs_skip_seen=args.zs_skip_seen,
        top8_zs_reserve_k=args.top8_zs_reserve_k,
        seen_penalty=args.seen_penalty,
        ablate_dep_groups=ablate_groups,
    )
    def _fmt(m: dict[str, float]) -> str:
        return (
            f"r8={m['novel_r8']:.4f} r32={m['novel_r32']:.4f} rep={m['repeat']:.4f} "
            f"amz32={m['amazon_r32']:.4f} gml32={m['gmail_r32']:.4f} phn32={m['phone_r32']:.4f} "
            f"lgn32={m['login_r32']:.4f} authΔ(u/l)={m['auth_d_unlog']:+.2f}/{m['auth_d_log']:+.2f}"
        )

    # ZeroShot baseline
    for tag, ss in [("dev57", dev_samples), ("test_normal", tn_samples), ("tc", tc_samples)]:
        m = evaluate_dataset(None, ss, cache, device, **eval_kw)
        print(f"  [Baseline PureZeroShot | {tag:11s}] {_fmt(m)}", flush=True)

    model_cfg: dict[str, Any] = {
        "emb_dim": 1024,
        "hidden_dim": int(args.hidden_dim),
        "zs_scale": 20.0,
        "seen_penalty": float(args.seen_penalty),
        "dep_feat_dim": DEP_FEAT_DIM,
        "backbone": args.backbone,
        "disable_t0_gate": bool(args.disable_t0_gate),
        "disable_api_in": bool(args.disable_api_in),
        "trainable_api_proj": bool(args.trainable_api_proj),
        "ablate_dep_groups": ablate_groups,
        "disable_ret_fields": bool(args.disable_ret_fields),
        "use_md5_ret_hash": bool(args.use_md5_ret_hash),
    }

    def _build_model(cfg: dict[str, Any]) -> DecoupledDependencyRetriever:
        return DecoupledDependencyRetriever(
            emb_dim=int(cfg["emb_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            zs_scale=float(cfg["zs_scale"]),
            seen_penalty=float(cfg["seen_penalty"]),
            dep_feat_dim=int(cfg["dep_feat_dim"]),
            backbone=str(cfg.get("backbone", "gru")),
            disable_t0_gate=bool(cfg.get("disable_t0_gate", False)),
            disable_api_in=bool(cfg.get("disable_api_in", False)),
            trainable_api_proj=bool(cfg.get("trainable_api_proj", False)),
        ).to(device)

    model = _build_model(model_cfg)
    if args.init_ckpt:
        ckpt_obj = torch.load(Path(args.init_ckpt), map_location=device, weights_only=False)
        saved_cfg = dict(ckpt_obj.get("model_cfg") or {}) if isinstance(ckpt_obj, dict) else {}
        if saved_cfg:
            model_cfg.update(saved_cfg)
            model = _build_model(model_cfg)
            eval_kw["ablate_dep_groups"] = list(model_cfg.get("ablate_dep_groups") or [])
        sd = ckpt_obj.get("model_state_dict", ckpt_obj)
        model.load_state_dict(sd, strict=True)
        print(f"[DecoupledDep] Loaded checkpoint: {args.init_ckpt}", flush=True)

    if args.eval_only:
        print("\n=== Eval-Only Comparison ===", flush=True)
        for tag, ss in [("dev57", dev_samples), ("test_normal", tn_samples), ("tc", tc_samples)]:
            m = evaluate_dataset(model, ss, cache, device, **eval_kw)
            print(f"  [EvalOnly | {tag:11s}] {_fmt(m)}", flush=True)
        return

    # 需要存 task_vec_np 供 trainable_api_proj 使用
    if args.trainable_api_proj:
        for ss in (train_samples, dev_samples, tn_samples, tc_samples):
            for s in ss:
                if s["task_id"] in cache.task_id_to_idx:
                    s["task_vec_np"] = cache.task_vecs_np[cache.task_id_to_idx[s["task_id"]]]

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    # Seen-domain candidate indices for Stage 1 (strictly exclude unseen apps unless --disable-domain-mask!)
    dom_idxs = list(range(len(cache.api_ids))) if args.disable_domain_mask else cache.seen_domain_indices
    dom_pos_map = {aidx: j for j, aidx in enumerate(dom_idxs)}
    dom_anc_t = cache.api_anchor_t[dom_idxs].unsqueeze(0).to(device)
    dom_in_t = cache.api_in_t[dom_idxs].unsqueeze(0).to(device)
    mask_tag = "ALL-451 (NO domain mask)" if args.disable_domain_mask else f"Domain-Masked ({len(dom_idxs)} seen-app APIs)"

    stage1_samples = [s for s in train_samples if len(s["hstate"]["h_api_idxs"]) > 0 and any(p in dom_pos_map for p in s["novel_ok_future"])]
    print(f"\n=== Stage 1: {mask_tag} InfoNCE + {args.task_dropout:.0%} Task-Dropout (steps={len(stage1_samples)}) ===", flush=True)

    run_dir = Path("appworld_v2/data_store/4_runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1e9

    for ep in range(1, args.stage1_epochs + 1):
        t0 = time.monotonic()
        model.train()
        random.shuffle(stage1_samples)
        losses: list[float] = []
        for b0 in range(0, len(stage1_samples), args.batch_size):
            batch = stage1_samples[b0 : b0 + args.batch_size]
            b_losses = []
            for s in batch:
                h_t, hist_lens = _encode_h_tensor(model, cache, s, device)
                if args.trainable_api_proj:
                    proj_dom = F.normalize(model.anchor_proj(dom_anc_t.squeeze(0)), p=2, dim=-1)
                    tv_t = torch.from_numpy(s["task_vec_np"]).to(device)
                    zs_dom_t = (tv_t @ proj_dom.T) * float(model.zs_scale)
                    zs_dom = zs_dom_t.detach().cpu().numpy()
                else:
                    zs_dom = s["zs_all_np"][dom_idxs]
                    zs_dom_t = torch.from_numpy(zs_dom).to(device)
                dep_np, seen_np = cache.build_dep_features(dom_idxs, zs_dom, s["hstate"], s["state_features"], s["prev_ret_set"])
                if ablate_groups:
                    dep_np = apply_dep_group_ablation(dep_np, ablate_groups)
                # Task-Dropout: zero out static ZS anchor & feat[0]
                if random.random() < args.task_dropout:
                    zs_in_t = torch.zeros_like(zs_dom_t)
                    dep_np[:, 0] = 0.0
                else:
                    zs_in_t = zs_dom_t
                logits, _, _ = model.score_candidates(
                    h_t, hist_lens,
                    zs_in_t.unsqueeze(0),
                    dom_anc_t, dom_in_t,
                    torch.from_numpy(dep_np).unsqueeze(0).to(device),
                    torch.from_numpy(seen_np).unsqueeze(0).to(device),
                )
                l1d = logits.squeeze(0)
                pos_dom = [dom_pos_map[p] for p in s["novel_ok_future"] if p in dom_pos_map]
                log_z = torch.logsumexp(l1d, dim=-1)
                log_pos = torch.logsumexp(l1d[torch.tensor(pos_dom, dtype=torch.long, device=device)], dim=-1)
                b_losses.append(log_z - log_pos)
            loss = torch.stack(b_losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        dm = evaluate_dataset(model, dev_samples, cache, device, **eval_kw)
        sc = dm["novel_r8"] - 0.5 * dm["repeat"]
        print(f"[Stage1] Ep {ep}/{args.stage1_epochs} ({time.monotonic()-t0:.1f}s) loss={np.mean(losses):.4f} | dev57: {_fmt(dm)}", flush=True)
        if sc > best_score:
            best_score = sc
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "model_cfg": model_cfg}, run_dir / "stage1_best.pt")

    model.load_state_dict(torch.load(run_dir / "stage1_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    for tag, ss in [("dev57", dev_samples), ("test_normal", tn_samples), ("tc", tc_samples)]:
        m = evaluate_dataset(model, ss, cache, device, **eval_kw)
        print(f"  [After Stage1 | {tag:11s}] {_fmt(m)}", flush=True)

    # Stage 2: Zero-HP Marginal Credit Offline RL
    print(f"\n=== Stage 2: Offline RL ({args.stage2_epochs} epochs, reward={args.stage2_reward_mode}, adv={args.stage2_adv_norm}, kl={args.stage2_kl_coef}, aux={args.stage2_aux_coef}, no_clip={args.stage2_no_clip}) ===", flush=True)
    ref_model = _build_model(model_cfg)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p_ref in ref_model.parameters():
        p_ref.requires_grad_(False)

    # Precompute advantage normalization & Stage1 reference logits on stochastic explore steps
    rl_samples = []
    task_r = defaultdict(list)
    for s in train_samples:
        if s["is_stochastic"] and len(s["hstate"]["h_api_idxs"]) > 0 and s["rem_apis"] and s["explore_chosen_tools"]:
            if all(a in cache.api_id_to_idx for a in s["rem_apis"]) and all(a in s["rem_apis"] for a in s["explore_chosen_tools"]):
                rl_samples.append(s)
                task_r[s["task_id"]].extend(s["slot_rewards"])
    all_r = [r for vs in task_r.values() for r in vs]
    g_mean, g_std = (float(np.mean(all_r)), float(np.std(all_r))) if all_r else (0.0, 1.0)
    t_stats = {tid: (float(np.mean(vs)), float(np.std(vs)) if len(vs) >= 4 and float(np.std(vs)) >= 1e-4 else g_std) for tid, vs in task_r.items()}

    with torch.no_grad():
        for s in rl_samples:
            c_idxs = [cache.api_id_to_idx[a] for a in s["rem_apis"]]
            s["rl_c_idxs"] = c_idxs
            rmap = {a: i for i, a in enumerate(s["rem_apis"])}
            s["rl_chosen"] = [rmap[a] for a in s["explore_chosen_tools"]]
            if args.stage2_adv_norm == "global":
                s["rl_advs"] = [(r - g_mean) / (g_std + 1e-6) if g_std >= 1e-6 else 0.0 for r in s["slot_rewards"]]
            elif args.stage2_adv_norm == "step":
                sm = float(np.mean(s["slot_rewards"]))
                ss_std = float(np.std(s["slot_rewards"]))
                if ss_std < 1e-4:
                    ss_std = g_std
                s["rl_advs"] = [(r - sm) / (ss_std + 1e-6) if ss_std >= 1e-6 else 0.0 for r in s["slot_rewards"]]
            else:
                tm, ts = t_stats.get(s["task_id"], (g_mean, g_std))
                s["rl_advs"] = [(r - tm) / (ts + 1e-6) if ts >= 1e-6 else 0.0 for r in s["slot_rewards"]]
            if args.trainable_api_proj:
                proj_c = F.normalize(ref_model.anchor_proj(cache.api_anchor_t[c_idxs].to(device)), p=2, dim=-1)
                tv_t = torch.from_numpy(s["task_vec_np"]).to(device)
                zs_c = (tv_t @ proj_c.T).cpu().numpy() * float(ref_model.zs_scale)
            else:
                zs_c = s["zs_all_np"][c_idxs]
            dep_np, seen_np = cache.build_dep_features(c_idxs, zs_c, s["hstate"], s["state_features"], s["prev_ret_set"])
            if ablate_groups:
                dep_np = apply_dep_group_ablation(dep_np, ablate_groups)
            s["rl_dep_np"] = dep_np
            s["rl_seen_np"] = seen_np
            h_t, hl = _encode_h_tensor(ref_model, cache, s, device)
            ref_l, _, _ = ref_model.score_candidates(
                h_t, hl,
                torch.from_numpy(zs_c).unsqueeze(0).to(device),
                cache.api_anchor_t[c_idxs].unsqueeze(0).to(device),
                cache.api_in_t[c_idxs].unsqueeze(0).to(device),
                torch.from_numpy(dep_np).unsqueeze(0).to(device),
                torch.from_numpy(seen_np).unsqueeze(0).to(device),
            )
            s["rl_ref_logits"] = ref_l.squeeze(0).cpu()

    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_rl_score = best_score
    for ep in range(1, args.stage2_epochs + 1):
        t0 = time.monotonic()
        model.train()
        random.shuffle(rl_samples)
        rl_losses = []
        for b0 in range(0, len(rl_samples), args.batch_size):
            batch = rl_samples[b0 : b0 + args.batch_size]
            pg_terms, kl_terms, aux_terms = [], [], []
            for s in batch:
                c_idxs = s["rl_c_idxs"]
                h_t, hl = _encode_h_tensor(model, cache, s, device)
                if args.trainable_api_proj:
                    proj_c = F.normalize(model.anchor_proj(cache.api_anchor_t[c_idxs].to(device)), p=2, dim=-1)
                    tv_t = torch.from_numpy(s["task_vec_np"]).to(device)
                    zs_c_t = (tv_t @ proj_c.T) * float(model.zs_scale)
                else:
                    zs_c_t = torch.from_numpy(s["zs_all_np"][c_idxs]).to(device)
                logits, _, _ = model.score_candidates(
                    h_t, hl,
                    zs_c_t.unsqueeze(0),
                    cache.api_anchor_t[c_idxs].unsqueeze(0).to(device),
                    cache.api_in_t[c_idxs].unsqueeze(0).to(device),
                    torch.from_numpy(s["rl_dep_np"]).unsqueeze(0).to(device),
                    torch.from_numpy(s["rl_seen_np"]).unsqueeze(0).to(device),
                )
                l1d = logits.squeeze(0)
                ref_1d = s["rl_ref_logits"].to(device)
                masks = s["action_masks"]
                lps = s["old_log_probs"]
                if masks and lps and len(masks) == len(s["rl_chosen"]):
                    for j, ci in enumerate(s["rl_chosen"]):
                        vm = torch.tensor([bool(v) for v in masks[j]], dtype=torch.bool, device=device)
                        lp = F.log_softmax(l1d.masked_fill(~vm, -1e9), dim=-1)
                        lq = F.log_softmax(ref_1d.masked_fill(~vm, -1e9), dim=-1)
                        p_cur = torch.exp(lp)
                        kl_terms.append(torch.where(vm, p_cur * (lp - lq), torch.zeros_like(p_cur)).sum())
                        ratio = torch.exp(torch.clamp(lp[ci] - float(lps[j + 4]), -5.0, 5.0))
                        adv = float(s["rl_advs"][j])
                        if args.stage2_no_clip:
                            pg_terms.append(-(ratio * adv))
                        else:
                            pg_terms.append(-torch.minimum(ratio * adv, torch.clamp(ratio, 0.2, 2.5) * adv))
                pos_c = [i for i, aidx in enumerate(c_idxs) if aidx in set(s["novel_ok_future"])]
                if pos_c:
                    aux_terms.append(torch.logsumexp(l1d, dim=-1) - torch.logsumexp(l1d[torch.tensor(pos_c, dtype=torch.long, device=device)], dim=-1))
            if not pg_terms:
                continue
            loss = (
                torch.stack(pg_terms).mean()
                + float(args.stage2_kl_coef) * torch.stack(kl_terms).mean()
                + (float(args.stage2_aux_coef) * torch.stack(aux_terms).mean() if (aux_terms and args.stage2_aux_coef > 0) else 0.0)
            )
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            rl_losses.append(float(loss.item()))

        dm = evaluate_dataset(model, dev_samples, cache, device, **eval_kw)
        sc = dm["novel_r8"] - 0.5 * dm["repeat"]
        print(f"[Stage2] Ep {ep}/{args.stage2_epochs} ({time.monotonic()-t0:.1f}s) loss={np.mean(rl_losses):.4f} | dev57: {_fmt(dm)}", flush=True)
        if sc >= best_rl_score:
            best_rl_score = sc
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "model_cfg": model_cfg}, run_dir / "best_model.pt")

    if (run_dir / "best_model.pt").exists():
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)["model_state_dict"])
    print("\n=== Final Offline Comparison ===", flush=True)
    for tag, ss in [("dev57", dev_samples), ("test_normal", tn_samples), ("tc", tc_samples)]:
        m = evaluate_dataset(model, ss, cache, device, **eval_kw)
        print(f"  [After Stage2 | {tag:11s}] {_fmt(m)}", flush=True)


if __name__ == "__main__":
    main()
