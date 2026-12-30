"""Pure-stdlib trajectory logging, Plackett-Luce sampling, causal reward recomputation,
and 9-file JSONL persistence for AppWorld v2 experiments.

Strictly aligned with `实验说明todo.md` Sections 3 (3.1-3.6) and 4, and the causal
slot reward formula in `appworld_v2/scripts/train_phase2_guided.py`.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Constants & reward configuration
# ---------------------------------------------------------------------------

DEFAULT_REWARD_CONFIG: dict[str, Any] = {
    "version": "v1_causal_slot",
    "gamma": 0.95,
    "w_used_ok": 1.0,
    "w_used_err": 0.2,
    "miss_penalty": -0.3,
    "w_term_used": 1.0,
    "w_term_unused": 0.15,
    "w_unit_pass": 0.5,
}

_SAFE_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "max_tokens",
        "prompt_tokens",
        "completion_tokens",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "avg_input_tokens",
        "avg_output_tokens",
        "avg_reasoning_tokens",
        "avg_total_tokens",
    }
)

_SENSITIVE_KEY_PATTERNS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "private_key",
)

_REDACTED = "***REDACTED***"


# ---------------------------------------------------------------------------
# Safety, sanitization, and metadata helpers
# ---------------------------------------------------------------------------

def _is_sensitive_key(key: str) -> bool:
    low = key.lower().strip()
    if low in _SAFE_TOKEN_KEYS:
        return False
    return any(pat in low for pat in _SENSITIVE_KEY_PATTERNS)


def sanitize_sensitive_dict(obj: Any) -> Any:
    """Recursively redact sensitive keys (api_key/secret/password/token) while
    preserving LLM token-count fields."""
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            k_str = str(k)
            if _is_sensitive_key(k_str):
                out[k] = None if v is None else _REDACTED
            else:
                out[k] = sanitize_sensitive_dict(v)
        return out
    if isinstance(obj, list):
        return [sanitize_sensitive_dict(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_sensitive_dict(item) for item in obj]
    return obj


def _truncate_str(text: str, max_str_chars: int) -> str:
    if max_str_chars > 0 and len(text) > max_str_chars:
        omitted = len(text) - max_str_chars
        return f"{text[:max_str_chars]}... [truncated {omitted} chars]"
    return text


def safe_json_value(
    obj: Any,
    max_str_chars: int = 8000,
    max_items: int = 200,
    *,
    _depth: int = 0,
    _max_depth: int = 32,
) -> Any:
    """Convert arbitrary Python objects into strict JSON-serializable values."""
    if _depth > _max_depth:
        return _truncate_str(str(obj), max_str_chars)

    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, str):
        return _truncate_str(obj, max_str_chars)
    if isinstance(obj, (bytes, bytearray)):
        return _truncate_str(obj.decode("utf-8", errors="replace"), max_str_chars)
    if isinstance(obj, Path):
        return _truncate_str(str(obj), max_str_chars)
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()

    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        items = list(obj.items())
        limit = max_items if max_items > 0 else len(items)
        for k, v in items[:limit]:
            out[str(k)] = safe_json_value(
                v,
                max_str_chars=max_str_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        if len(items) > limit:
            out["__truncated_items__"] = len(items) - limit
        return out

    if isinstance(obj, (list, tuple, set)):
        seq = list(obj)
        limit = max_items if max_items > 0 else len(seq)
        out_list = [
            safe_json_value(
                item,
                max_str_chars=max_str_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
            for item in seq[:limit]
        ]
        if len(seq) > limit:
            out_list.append(f"... [truncated {len(seq) - limit} items]")
        return out_list

    # Handle numpy/torch-like objects without importing them.
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return safe_json_value(
                obj.item(),
                max_str_chars=max_str_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        try:
            return safe_json_value(
                obj.tolist(),
                max_str_chars=max_str_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        except Exception:
            pass
    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        try:
            return safe_json_value(
                obj.to_dict(),
                max_str_chars=max_str_chars,
                max_items=max_items,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        except Exception:
            pass

    return _truncate_str(str(obj), max_str_chars)


def _json_fallback(obj: Any) -> Any:
    """Lossless-friendly fallback serializer for JSONL persistence."""
    return safe_json_value(obj, max_str_chars=0, max_items=0)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_fallback) + "\n"
    _atomic_write_text(path, text)


def _run_git(repo_root: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _detect_appworld_version(appworld_root: str | None) -> str:
    pkg_ver: str | None = None
    try:
        pkg_ver = importlib.metadata.version("appworld")
    except Exception:
        pkg_ver = None

    if appworld_root:
        root_p = Path(appworld_root)
        version_file = root_p / "data" / "version.txt"
        if version_file.is_file():
            try:
                data_ver = version_file.read_text(encoding="utf-8").strip()
                if pkg_ver:
                    return f"appworld=={pkg_ver} (data={data_ver})"
                return f"appworld_data={data_ver}"
            except OSError:
                pass
    if pkg_ver:
        return f"appworld=={pkg_ver}"
    if appworld_root:
        return f"appworld_root:{appworld_root}"
    return "unknown"


def collect_manifest(
    repo_root: Path,
    *,
    llm_model: str,
    thinking_mode: str | None,
    retriever_checkpoint: str | None,
    appworld_root: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect reproducible run manifest metadata (code, model, retriever, env)."""
    root = Path(repo_root)
    git_commit = _run_git(root, ["rev-parse", "HEAD"]) or "unknown"
    git_status = _run_git(root, ["status", "--porcelain"])
    git_dirty = None if git_status is None else (len(git_status) > 0)

    manifest: dict[str, Any] = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "llm_model": llm_model,
        "thinking_mode": thinking_mode,
        "retriever_checkpoint": str(retriever_checkpoint) if retriever_checkpoint is not None else None,
        "code_version": git_commit,
        "git_dirty": git_dirty,
        "environment_version": _detect_appworld_version(appworld_root),
        "appworld_root": str(appworld_root) if appworld_root is not None else None,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if extra is not None:
        manifest["extra"] = safe_json_value(sanitize_sensitive_dict(extra))
    return manifest


def build_tool_catalog_payload(
    api_ids: list[str],
    compact_docs: dict[str, str],
    raw_catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic tool catalog mapping and SHA256-16 `catalog_version`."""
    raw_by_id: dict[str, dict[str, Any]] = {}
    if raw_catalog:
        for entry in raw_catalog:
            if not isinstance(entry, dict):
                continue
            eid = entry.get("api_id") or entry.get("tool_id")
            if not eid and entry.get("app_name") and entry.get("api_name"):
                eid = f"{entry['app_name']}.{entry['api_name']}"
            if eid:
                raw_by_id[str(eid)] = entry

    tools: dict[str, dict[str, Any]] = {}
    hash_items: list[tuple[str, str]] = []
    for api_id in api_ids:
        tid = str(api_id)
        if "." in tid:
            app_name, api_name = tid.split(".", 1)
        else:
            app_name, api_name = "", tid
        doc = str(compact_docs.get(tid, ""))
        doc_hash = hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]
        tool_entry: dict[str, Any] = {
            "tool_id": tid,
            "app_name": app_name,
            "api_name": api_name,
            "compact_doc": doc,
            "doc_sha256": doc_hash,
        }
        if tid in raw_by_id:
            tool_entry["raw_spec"] = safe_json_value(raw_by_id[tid])
        tools[tid] = tool_entry
        hash_items.append((tid, doc))

    canonical = json.dumps(sorted(hash_items), ensure_ascii=False, separators=(",", ":"))
    catalog_version = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    return {
        "catalog_version": catalog_version,
        "num_tools": len(api_ids),
        "api_ids": [str(a) for a in api_ids],
        "tools": tools,
    }


# ---------------------------------------------------------------------------
# Plackett-Luce sampling without replacement (pure Python)
# ---------------------------------------------------------------------------

def sample_plackett_luce_step(
    logits: Sequence[float],
    k: int,
    *,
    temperature: float = 1.0,
    stochastic: bool = True,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Sample (or greedily select) `k` distinct local indices via Plackett-Luce.

    Returns conditional selection probabilities, per-slot 0/1 masks, log-probs,
    joint log-prob, and per-slot selection types.
    """
    n = len(logits)
    k_eff = min(max(0, int(k)), n)
    if stochastic and temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temperature}")

    logit_vals = [float(x) for x in logits]
    available = [True] * n

    chosen_local_indices: list[int] = []
    action_masks: list[list[int]] = []
    selection_probs: list[float] = []
    action_log_probs: list[float] = []
    selection_types: list[str] = []

    if not stochastic:
        for _ in range(k_eff):
            mask = [1 if available[i] else 0 for i in range(n)]
            avail_indices = [i for i in range(n) if available[i]]
            # Deterministic argmax with tie-breaking by smaller index.
            best_idx = max(avail_indices, key=lambda i: (logit_vals[i], -i))
            available[best_idx] = False
            chosen_local_indices.append(best_idx)
            action_masks.append(mask)
            selection_probs.append(1.0)
            action_log_probs.append(0.0)
            selection_types.append("deterministic")

        return {
            "chosen_local_indices": chosen_local_indices,
            "action_masks": action_masks,
            "selection_probs": selection_probs,
            "action_log_probs": action_log_probs,
            "joint_action_log_prob": 0.0,
            "selection_types": selection_types,
        }

    gen = rng if rng is not None else random.Random()
    temp = float(temperature)

    for _ in range(k_eff):
        mask = [1 if available[i] else 0 for i in range(n)]
        avail_indices = [i for i in range(n) if available[i]]
        scaled = [logit_vals[i] / temp for i in avail_indices]
        max_s = max(scaled)
        exps = [math.exp(s - max_s) for s in scaled]
        sum_exp = sum(exps)
        log_z = max_s + math.log(sum_exp)
        probs = [e / sum_exp for e in exps]

        u = gen.random()
        cdf = 0.0
        picked_pos = len(avail_indices) - 1
        for pos, p in enumerate(probs):
            cdf += p
            if u < cdf:
                picked_pos = pos
                break

        chosen_idx = avail_indices[picked_pos]
        chosen_log_prob = float(scaled[picked_pos] - log_z)
        chosen_prob = float(math.exp(chosen_log_prob))

        available[chosen_idx] = False
        chosen_local_indices.append(chosen_idx)
        action_masks.append(mask)
        selection_probs.append(chosen_prob)
        action_log_probs.append(chosen_log_prob)
        selection_types.append("stochastic")

    joint_log_prob = float(sum(action_log_probs))
    return {
        "chosen_local_indices": chosen_local_indices,
        "action_masks": action_masks,
        "selection_probs": selection_probs,
        "action_log_probs": action_log_probs,
        "joint_action_log_prob": joint_log_prob,
        "selection_types": selection_types,
    }


# ---------------------------------------------------------------------------
# Offline causal reward recomputation
# ---------------------------------------------------------------------------

def _is_supervisor_call(call: dict[str, Any]) -> bool:
    if call.get("is_supervisor") is True:
        return True
    app_name = str(call.get("app_name") or "")
    tool_id = str(call.get("tool_id") or "")
    return app_name == "supervisor" or tool_id.startswith("supervisor.")


def recompute_causal_rewards(
    steps: list[dict[str, Any]],
    api_calls: list[dict[str, Any]],
    evaluation: dict[str, Any],
    reward_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Recompute step/tool causal slot rewards from raw trajectory evidence.

    Exact formula from `train_phase2_guided.py` (lines 486-530):
      r_term = (1.0 if task_success else 0.0) + w_unit_pass * (passed_tests / max(1, total_tests))
      disc = gamma ** (n_steps - 1 - pos)
      miss_pen = miss_penalty if had_miss else 0.0
      if used_ok or used_err at or after step pos:
          r_slot = w_used_ok * used_ok + w_used_err * used_err + miss_pen + disc * w_term_used * r_term
      else:
          r_slot = miss_pen + disc * w_term_unused * r_term
    """
    cfg = dict(DEFAULT_REWARD_CONFIG)
    if reward_config:
        cfg.update(reward_config)

    gamma = float(cfg["gamma"])
    w_used_ok = float(cfg["w_used_ok"])
    w_used_err = float(cfg["w_used_err"])
    miss_penalty = float(cfg["miss_penalty"])
    w_term_used = float(cfg["w_term_used"])
    w_term_unused = float(cfg["w_term_unused"])
    w_unit_pass = float(cfg["w_unit_pass"])

    task_success = bool(
        evaluation.get("task_success", evaluation.get("terminal_success", False))
    )
    passed_tests = int(
        evaluation.get("passed_tests", evaluation.get("unit_pass_count", 0)) or 0
    )
    total_tests = int(
        evaluation.get("total_tests", evaluation.get("unit_total_count", 1)) or 1
    )
    r_term = (1.0 if task_success else 0.0) + w_unit_pass * (
        passed_tests / max(1, total_tests)
    )

    sorted_steps = sorted(steps, key=lambda s: int(s.get("step_id", 0)))
    n_steps = len(sorted_steps)
    if n_steps == 0:
        return [], 0.0

    step_id_to_pos: dict[int, int] = {
        int(s.get("step_id", idx)): idx for idx, s in enumerate(sorted_steps)
    }

    calls_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for call in api_calls:
        if not isinstance(call, dict):
            continue
        sid = int(call.get("step_id", -1))
        calls_by_step[sid].append(call)

    last_ok_pos: dict[str, int] = {}
    last_err_pos: dict[str, int] = {}
    ok_steps_by_tool: dict[str, list[int]] = defaultdict(list)
    err_steps_by_tool: dict[str, list[int]] = defaultdict(list)
    had_miss_by_pos: list[bool] = [False] * n_steps
    miss_apis_by_pos: list[list[str]] = [[] for _ in range(n_steps)]

    for pos, step in enumerate(sorted_steps):
        sid = int(step.get("step_id", pos))
        visible_now = set(step.get("visible_tools") or []) | set(
            step.get("selected_tool_ids") or []
        )
        step_misses: list[str] = []
        seen_miss: set[str] = set()

        for call in calls_by_step.get(sid, []):
            if _is_supervisor_call(call):
                continue
            tid = str(call.get("tool_id") or "")
            if not tid:
                continue
            ok = bool(call.get("success", False))
            if ok:
                last_ok_pos[tid] = pos
                if not ok_steps_by_tool[tid] or ok_steps_by_tool[tid][-1] != sid:
                    ok_steps_by_tool[tid].append(sid)
            else:
                last_err_pos[tid] = pos
                if not err_steps_by_tool[tid] or err_steps_by_tool[tid][-1] != sid:
                    err_steps_by_tool[tid].append(sid)

            vis_flag = call.get("visible_at_call")
            is_miss = (not vis_flag) if isinstance(vis_flag, bool) else (tid not in visible_now)
            if is_miss and tid not in seen_miss:
                seen_miss.add(tid)
                step_misses.append(tid)

        had_miss_by_pos[pos] = len(step_misses) > 0
        miss_apis_by_pos[pos] = step_misses

    reward_records: list[dict[str, Any]] = []
    episode_reward_acc = 0.0

    for pos, step in enumerate(sorted_steps):
        sid = int(step.get("step_id", pos))
        disc = float(gamma ** (n_steps - 1 - pos))
        had_miss = had_miss_by_pos[pos]
        miss_pen = float(miss_penalty) if had_miss else 0.0

        selected_tools = [str(t) for t in (step.get("selected_tool_ids") or [])]
        raw_sel_type = step.get("selection_type")
        sel_types_list: list[str | None]
        if isinstance(raw_sel_type, list):
            sel_types_list = [str(x) if x is not None else None for x in raw_sel_type]
        elif isinstance(raw_sel_type, str):
            sel_types_list = [raw_sel_type] * len(selected_tools)
        else:
            sel_types_list = [None] * len(selected_tools)

        tool_rewards: list[dict[str, Any]] = []
        for s_idx, tid in enumerate(selected_tools):
            used_ok = 1.0 if last_ok_pos.get(tid, -1) >= pos else 0.0
            used_err = 1.0 if (used_ok == 0.0 and last_err_pos.get(tid, -1) >= pos) else 0.0
            used_future = (used_ok > 0.0) or (used_err > 0.0)

            imm_ok = w_used_ok * used_ok
            imm_err = w_used_err * used_err
            term_credit = disc * (w_term_used if used_future else w_term_unused) * r_term
            r_slot = float(imm_ok + imm_err + miss_pen + term_credit)

            called_ok_future = [
                s for s in ok_steps_by_tool.get(tid, []) if step_id_to_pos.get(s, -1) >= pos
            ]
            called_err_future = [
                s for s in err_steps_by_tool.get(tid, []) if step_id_to_pos.get(s, -1) >= pos
            ]
            all_future = sorted(set(called_ok_future) | set(called_err_future))
            first_used_step = all_future[0] if all_future else None
            used_lag = (first_used_step - sid) if first_used_step is not None else None

            sel_type = sel_types_list[s_idx] if s_idx < len(sel_types_list) else None
            tool_rewards.append(
                {
                    "tool_id": tid,
                    "selection_index": s_idx,
                    "selection_type": sel_type,
                    "reward": r_slot,
                    "components": {
                        "used_ok": float(imm_ok),
                        "used_err": float(imm_err),
                        "miss_penalty": float(miss_pen),
                        "terminal_credit": float(term_credit),
                    },
                    "evidence": {
                        "shown_at_step": sid,
                        "used_ok_at_or_after": bool(used_ok > 0.0),
                        "used_err_at_or_after": bool(used_err > 0.0),
                        "called_ok_steps": called_ok_future,
                        "called_err_steps": called_err_future,
                        "first_used_step": first_used_step,
                        "used_lag_steps": used_lag,
                        "had_step_miss": had_miss,
                        "task_success": task_success,
                        "passed_tests": passed_tests,
                        "total_tests": total_tests,
                        "discount": disc,
                    },
                }
            )

        if tool_rewards:
            sum_tr = float(sum(tr["reward"] for tr in tool_rewards))
            step_reward = float(sum_tr / len(tool_rewards))
        else:
            sum_tr = 0.0
            step_reward = float(miss_pen + disc * w_term_unused * r_term)

        episode_reward_acc += step_reward

        reward_records.append(
            {
                "run_id": step.get("run_id", evaluation.get("run_id")),
                "episode_id": step.get("episode_id", evaluation.get("episode_id")),
                "task_id": step.get("task_id", evaluation.get("task_id")),
                "step_id": sid,
                "step_reward": step_reward,
                "tool_rewards": tool_rewards,
                "reward_components": {
                    "discount": disc,
                    "r_term": float(r_term),
                    "had_miss": had_miss,
                    "miss_apis": miss_apis_by_pos[pos],
                    "miss_penalty": float(miss_pen),
                    "num_selected_tools": len(tool_rewards),
                    "num_used_ok_tools": sum(
                        1 for tr in tool_rewards if tr["evidence"]["used_ok_at_or_after"]
                    ),
                    "num_used_err_tools": sum(
                        1 for tr in tool_rewards if tr["evidence"]["used_err_at_or_after"]
                    ),
                    "mean_tool_reward": step_reward,
                    "sum_tool_reward": sum_tr,
                },
                "reward_config": dict(cfg),
                "episode_reward": 0.0,  # backfilled below
            }
        )

    episode_reward = float(episode_reward_acc)
    for rec in reward_records:
        rec["episode_reward"] = episode_reward

    return reward_records, episode_reward


# ---------------------------------------------------------------------------
# Incremental message reconstruction
# ---------------------------------------------------------------------------

def reconstruct_step_messages(
    steps: list[dict[str, Any]],
    target_step_id: int,
) -> list[dict[str, str]]:
    """Losslessly reconstruct full LLM `messages` sent at `target_step_id` by
    accumulating `step["messages"]["delta_messages"]` in `step_id` order."""
    sorted_steps = sorted(steps, key=lambda s: int(s.get("step_id", 0)))
    acc: list[dict[str, str]] = []
    target = int(target_step_id)

    for step in sorted_steps:
        sid = int(step.get("step_id", 0))
        if sid > target:
            break
        msg_obj = step.get("messages")
        if isinstance(msg_obj, dict):
            mode = msg_obj.get("mode")
            if mode == "full" and isinstance(msg_obj.get("messages"), list):
                acc = [dict(m) for m in msg_obj["messages"]]
            else:
                deltas = msg_obj.get("delta_messages") or []
                for m in deltas:
                    acc.append(dict(m))
        elif isinstance(msg_obj, list):
            acc = [dict(m) for m in msg_obj]
        if sid == target:
            break

    return acc


# ---------------------------------------------------------------------------
# Run summary aggregation
# ---------------------------------------------------------------------------

def _mean_or_none(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _compute_metrics_block(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(evaluations)
    if n == 0:
        return {
            "num_episodes": 0,
            "num_tasks": 0,
            "TGC": None,
            "SGC": None,
            "UnitPass": None,
            "avg_steps": None,
            "avg_input_tokens": None,
            "avg_output_tokens": None,
            "avg_reasoning_tokens": None,
            "avg_total_tokens": None,
            "avg_latency": None,
            "code_execution_success_rate": None,
            "tool_call_error_rate": None,
            "context_overflow_rate": None,
            "output_truncation_rate": None,
            "mean_block_tool_coverage": None,
            "mean_block_first_api_hit": None,
            "explored_used_rate": None,
            "avg_episode_reward": None,
        }

    unique_tasks = {str(ev.get("task_id", "")) for ev in evaluations if ev.get("task_id") is not None}
    successes = [
        1.0 if bool(ev.get("task_success", ev.get("terminal_success", False))) else 0.0
        for ev in evaluations
    ]
    tgc = float(sum(successes) / n)

    # SGC: scenario succeeds iff all episodes in that scenario succeeded.
    by_scenario: dict[str, list[bool]] = defaultdict(list)
    for ev in evaluations:
        tid = str(ev.get("task_id") or "")
        scen = str(ev.get("scenario_id") or (tid.split("_")[0] if "_" in tid else tid))
        by_scenario[scen].append(
            bool(ev.get("task_success", ev.get("terminal_success", False)))
        )
    sgc = (
        float(sum(1 for flags in by_scenario.values() if flags and all(flags)) / len(by_scenario))
        if by_scenario
        else None
    )

    # UnitPass: micro-averaged passed_tests / total_tests.
    passed_sum = 0
    total_sum = 0
    for ev in evaluations:
        p = ev.get("passed_tests", ev.get("unit_pass_count"))
        t = ev.get("total_tests", ev.get("unit_total_count"))
        if p is not None and t is not None:
            passed_sum += int(p)
            total_sum += int(t)
    unit_pass = float(passed_sum / total_sum) if total_sum > 0 else None

    steps_vals = [float(ev["total_steps"]) for ev in evaluations if ev.get("total_steps") is not None]
    in_tok_vals = [
        float(ev["input_tokens"] if ev.get("input_tokens") is not None else ev["prompt_tokens"])
        for ev in evaluations
        if ev.get("input_tokens") is not None or ev.get("prompt_tokens") is not None
    ]
    out_tok_vals = [
        float(ev["output_tokens"] if ev.get("output_tokens") is not None else ev["completion_tokens"])
        for ev in evaluations
        if ev.get("output_tokens") is not None or ev.get("completion_tokens") is not None
    ]
    reas_tok_vals = [
        float(ev["reasoning_tokens"])
        for ev in evaluations
        if ev.get("reasoning_tokens") is not None
    ]
    tot_tok_vals = [
        float(ev["total_tokens"])
        for ev in evaluations
        if ev.get("total_tokens") is not None
    ]
    lat_vals = [
        float(ev["total_latency"] if ev.get("total_latency") is not None else ev["seconds"])
        for ev in evaluations
        if ev.get("total_latency") is not None or ev.get("seconds") is not None
    ]

    # Code execution success rate (prefer micro counts, fallback to per-episode rate).
    code_ok_sum = 0
    code_tot_sum = 0
    code_rates: list[float] = []
    for ev in evaluations:
        if ev.get("code_exec_success_count") is not None and ev.get("code_exec_total_count") is not None:
            code_ok_sum += int(ev["code_exec_success_count"])
            code_tot_sum += int(ev["code_exec_total_count"])
        elif ev.get("code_execution_success_rate") is not None:
            code_rates.append(float(ev["code_execution_success_rate"]))
    code_exec_rate = (
        float(code_ok_sum / code_tot_sum) if code_tot_sum > 0 else _mean_or_none(code_rates)
    )

    # Tool call error rate (prefer micro counts, fallback to per-episode rate).
    call_err_sum = 0
    call_tot_sum = 0
    call_err_rates: list[float] = []
    for ev in evaluations:
        if ev.get("tool_call_error_count") is not None and ev.get("tool_call_total_count") is not None:
            call_err_sum += int(ev["tool_call_error_count"])
            call_tot_sum += int(ev["tool_call_total_count"])
        elif ev.get("tool_call_error_rate") is not None:
            call_err_rates.append(float(ev["tool_call_error_rate"]))
    tool_call_err_rate = (
        float(call_err_sum / call_tot_sum) if call_tot_sum > 0 else _mean_or_none(call_err_rates)
    )

    # Context overflow rate (episode-level fraction).
    overflow_cnt = sum(
        1
        for ev in evaluations
        if bool(ev.get("context_overflow", False))
        or str(ev.get("termination_reason") or "") == "context_overflow"
    )
    context_overflow_rate = float(overflow_cnt / n)

    # Output truncation rate (prefer step-level counts, fallback to per-episode rate / flag).
    trunc_step_sum = 0
    trunc_tot_steps = 0
    trunc_rates: list[float] = []
    trunc_ep_cnt = 0
    for ev in evaluations:
        if ev.get("output_truncated_steps") is not None and ev.get("total_steps") is not None:
            trunc_step_sum += int(ev["output_truncated_steps"])
            trunc_tot_steps += int(ev["total_steps"])
        elif ev.get("output_truncation_rate") is not None:
            trunc_rates.append(float(ev["output_truncation_rate"]))
        elif bool(ev.get("output_truncated", False)):
            trunc_ep_cnt += 1
    if trunc_tot_steps > 0:
        output_truncation_rate: float | None = float(trunc_step_sum / trunc_tot_steps)
    elif trunc_rates:
        output_truncation_rate = _mean_or_none(trunc_rates)
    else:
        output_truncation_rate = float(trunc_ep_cnt / n)

    cov_vals = [
        float(ev["mean_block_tool_coverage"])
        for ev in evaluations
        if ev.get("mean_block_tool_coverage") is not None
    ]
    first_hit_vals = [
        float(ev["mean_block_first_api_hit"])
        for ev in evaluations
        if ev.get("mean_block_first_api_hit") is not None
    ]

    exp_used_sum = 0
    exp_tot_sum = 0
    exp_rates: list[float] = []
    for ev in evaluations:
        if ev.get("explored_used_cnt") is not None and ev.get("explored_total_cnt") is not None:
            exp_used_sum += int(ev["explored_used_cnt"])
            exp_tot_sum += int(ev["explored_total_cnt"])
        elif ev.get("explored_used_rate") is not None:
            exp_rates.append(float(ev["explored_used_rate"]))
    explored_used_rate = (
        float(exp_used_sum / exp_tot_sum) if exp_tot_sum > 0 else _mean_or_none(exp_rates)
    )

    ep_rew_vals = [
        float(ev["episode_reward"])
        for ev in evaluations
        if ev.get("episode_reward") is not None
    ]

    return {
        "num_episodes": n,
        "num_tasks": len(unique_tasks),
        "TGC": tgc,
        "SGC": sgc,
        "UnitPass": unit_pass,
        "avg_steps": _mean_or_none(steps_vals),
        "avg_input_tokens": _mean_or_none(in_tok_vals),
        "avg_output_tokens": _mean_or_none(out_tok_vals),
        "avg_reasoning_tokens": _mean_or_none(reas_tok_vals),
        "avg_total_tokens": _mean_or_none(tot_tok_vals),
        "avg_latency": _mean_or_none(lat_vals),
        "code_execution_success_rate": code_exec_rate,
        "tool_call_error_rate": tool_call_err_rate,
        "context_overflow_rate": context_overflow_rate,
        "output_truncation_rate": output_truncation_rate,
        "mean_block_tool_coverage": _mean_or_none(cov_vals),
        "mean_block_first_api_hit": _mean_or_none(first_hit_vals),
        "explored_used_rate": explored_used_rate,
        "avg_episode_reward": _mean_or_none(ep_rew_vals),
    }


def compute_run_summary(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-strategy summary metrics from evaluation records."""
    summary = _compute_metrics_block(evaluations)
    by_strat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in evaluations:
        strat = str(ev.get("strategy_name") or ev.get("strategy") or "default")
        by_strat_groups[strat].append(ev)

    summary["by_strategy"] = {
        strat: _compute_metrics_block(group)
        for strat, group in sorted(by_strat_groups.items())
    }
    return summary


# ---------------------------------------------------------------------------
# 9-file TrajectoryRunWriter
# ---------------------------------------------------------------------------

def _sanitize_slug(slug: str) -> str:
    cleaned = re.sub(r"[/\\:\s]+", "_", str(slug).strip())
    return cleaned or "default_model"


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


class TrajectoryRunWriter:
    """Manages the 9-file trajectory run directory with crash-safe commit semantics.

    Layout:
      <output_root>/<model_slug>/<run_id>/
        config.json, manifest.json, tool_catalog.json,
        episodes.jsonl, steps.jsonl, api_calls.jsonl, rewards.jsonl, evaluation.jsonl,
        summary.json
    """

    JSONL_NAMES: tuple[str, ...] = (
        "episodes.jsonl",
        "steps.jsonl",
        "api_calls.jsonl",
        "rewards.jsonl",
        "evaluation.jsonl",
    )

    def __init__(
        self,
        output_root: str | Path,
        model_slug: str,
        run_id: str,
        *,
        config: dict[str, Any] | None = None,
        manifest: dict[str, Any] | None = None,
        tool_catalog: dict[str, Any] | None = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.model_slug = _sanitize_slug(model_slug)
        self.run_id = str(run_id)
        self.run_dir = self.output_root / self.model_slug / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = self.run_dir / "config.json"
        self.manifest_path = self.run_dir / "manifest.json"
        self.tool_catalog_path = self.run_dir / "tool_catalog.json"
        self.episodes_path = self.run_dir / "episodes.jsonl"
        self.steps_path = self.run_dir / "steps.jsonl"
        self.api_calls_path = self.run_dir / "api_calls.jsonl"
        self.rewards_path = self.run_dir / "rewards.jsonl"
        self.evaluation_path = self.run_dir / "evaluation.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        if config is not None:
            self.write_config(config)
        if manifest is not None:
            self.write_manifest(manifest)
        if tool_catalog is not None:
            self.write_tool_catalog(tool_catalog)

        for fname in self.JSONL_NAMES:
            fpath = self.run_dir / fname
            if not fpath.exists():
                fpath.touch()

    def write_config(self, config: dict[str, Any]) -> None:
        sanitized = sanitize_sensitive_dict(config)
        _atomic_write_json(self.config_path, safe_json_value(sanitized, max_str_chars=0, max_items=0))

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        sanitized = sanitize_sensitive_dict(manifest)
        _atomic_write_json(self.manifest_path, safe_json_value(sanitized, max_str_chars=0, max_items=0))

    def write_tool_catalog(self, tool_catalog: dict[str, Any]) -> None:
        _atomic_write_json(self.tool_catalog_path, tool_catalog)

    def _append_jsonl(self, path: Path, records: Sequence[dict[str, Any]]) -> None:
        if not records:
            if not path.exists():
                path.touch()
            return
        with path.open("a", encoding="utf-8") as fh:
            for rec in records:
                line = json.dumps(rec, ensure_ascii=False, default=_json_fallback)
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def reconcile_incomplete_episodes(self) -> int:
        """Remove orphan lines whose `episode_id` is not committed in `evaluation.jsonl`.

        Also removes corrupt/truncated JSONL lines. Idempotent across repeated calls.
        Returns the total number of removed lines.
        """
        removed_total = 0

        # 1. Clean evaluation.jsonl and collect committed episode_ids.
        committed_ids: set[str] = set()
        valid_eval_lines: list[str] = []
        eval_dirty = False
        if self.evaluation_path.is_file():
            with self.evaluation_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    s = raw_line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        removed_total += 1
                        eval_dirty = True
                        continue
                    if not isinstance(rec, dict) or not rec.get("episode_id"):
                        removed_total += 1
                        eval_dirty = True
                        continue
                    committed_ids.add(str(rec["episode_id"]))
                    valid_eval_lines.append(s)
            if eval_dirty:
                content = ("\n".join(valid_eval_lines) + "\n") if valid_eval_lines else ""
                _atomic_write_text(self.evaluation_path, content)

        # 2. Filter the other 4 JSONL files against committed_ids.
        for path in (
            self.episodes_path,
            self.steps_path,
            self.api_calls_path,
            self.rewards_path,
        ):
            if not path.is_file():
                continue
            kept_lines: list[str] = []
            file_removed = 0
            with path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    s = raw_line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        file_removed += 1
                        continue
                    if not isinstance(rec, dict):
                        file_removed += 1
                        continue
                    ep_id = rec.get("episode_id")
                    if ep_id is not None and str(ep_id) in committed_ids:
                        kept_lines.append(s)
                    else:
                        file_removed += 1
            if file_removed > 0:
                removed_total += file_removed
                content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
                _atomic_write_text(path, content)

        # Refresh summary.json to stay consistent with committed evaluations.
        evals = _read_jsonl_records(self.evaluation_path)
        if evals or self.summary_path.exists():
            _atomic_write_json(self.summary_path, compute_run_summary(evals))

        return removed_total

    def load_completed_keys(self) -> set[tuple[str, str, int]]:
        """Return set of completed `(task_id, strategy_name, seed)` keys."""
        ep_meta: dict[str, dict[str, Any]] = {}
        for ep in _read_jsonl_records(self.episodes_path):
            ep_id = ep.get("episode_id")
            if ep_id is not None:
                ep_meta[str(ep_id)] = ep

        completed: set[tuple[str, str, int]] = set()
        for ev in _read_jsonl_records(self.evaluation_path):
            ep_id = str(ev.get("episode_id") or "")
            meta = ep_meta.get(ep_id, {})
            task_id = str(ev.get("task_id") or meta.get("task_id") or "")
            strategy_name = str(
                ev.get("strategy_name")
                or ev.get("strategy")
                or meta.get("strategy_name")
                or meta.get("strategy")
                or "default"
            )
            raw_seed = ev.get("seed")
            if raw_seed is None:
                raw_seed = meta.get("seed", 0)
            seed = int(raw_seed) if raw_seed is not None else 0
            if task_id:
                completed.add((task_id, strategy_name, seed))
        return completed

    def append_episode(self, bundle: dict[str, Any]) -> None:
        """Append one complete episode bundle to all 5 JSONL files and update `summary.json`.

        `evaluation.jsonl` is written last so it acts as the commit marker.
        """
        episode = bundle["episode"]
        steps = list(bundle.get("steps") or [])
        api_calls = list(bundle.get("api_calls") or [])
        rewards = list(bundle.get("rewards") or [])
        evaluation = bundle["evaluation"]

        self._append_jsonl(self.episodes_path, [episode])
        self._append_jsonl(self.steps_path, steps)
        self._append_jsonl(self.api_calls_path, api_calls)
        self._append_jsonl(self.rewards_path, rewards)
        self._append_jsonl(self.evaluation_path, [evaluation])

        evals = _read_jsonl_records(self.evaluation_path)
        _atomic_write_json(self.summary_path, compute_run_summary(evals))

    @staticmethod
    def compute_run_summary(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
        return compute_run_summary(evaluations)


# ---------------------------------------------------------------------------
# Human-readable trajectory review export
# ---------------------------------------------------------------------------

def _fmt_float(val: Any, digits: int = 4) -> str:
    if val is None:
        return "null"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def export_readable_episodes(
    run_dir: Path,
    out_md: Path,
    *,
    num_success: int = 1,
    num_fail: int = 1,
) -> Path:
    """Export selected success and failure episodes to a readable Markdown review report."""
    rdir = Path(run_dir)
    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = {
        str(rec["episode_id"]): rec
        for rec in _read_jsonl_records(rdir / "episodes.jsonl")
        if rec.get("episode_id") is not None
    }
    evaluations = _read_jsonl_records(rdir / "evaluation.jsonl")
    all_steps = _read_jsonl_records(rdir / "steps.jsonl")
    all_calls = _read_jsonl_records(rdir / "api_calls.jsonl")
    all_rewards = _read_jsonl_records(rdir / "rewards.jsonl")

    summary: dict[str, Any] = {}
    summary_file = rdir / "summary.json"
    if summary_file.is_file():
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    manifest: dict[str, Any] = {}
    manifest_file = rdir / "manifest.json"
    if manifest_file.is_file():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    steps_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in all_steps:
        if st.get("episode_id") is not None:
            steps_by_ep[str(st["episode_id"])].append(st)

    calls_by_ep_step: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for call in all_calls:
        if call.get("episode_id") is not None:
            calls_by_ep_step[(str(call["episode_id"]), int(call.get("step_id", 0)))].append(call)

    rewards_by_ep_step: dict[tuple[str, int], dict[str, Any]] = {}
    for rew in all_rewards:
        if rew.get("episode_id") is not None:
            rewards_by_ep_step[(str(rew["episode_id"]), int(rew.get("step_id", 0)))] = rew

    success_evals = [
        ev for ev in evaluations if bool(ev.get("task_success", ev.get("terminal_success", False)))
    ]
    fail_evals = [
        ev for ev in evaluations if not bool(ev.get("task_success", ev.get("terminal_success", False)))
    ]

    selected: list[tuple[str, dict[str, Any]]] = []
    for ev in success_evals[: max(0, int(num_success))]:
        selected.append(("SUCCESS", ev))
    for ev in fail_evals[: max(0, int(num_fail))]:
        selected.append(("FAIL", ev))

    lines: list[str] = []
    lines.append(f"# Trajectory Review Report: `{rdir.name}`")
    lines.append("")
    lines.append("## Run Overview")
    lines.append("")
    lines.append(f"- **Run Directory**: `{rdir}`")
    if manifest:
        lines.append(f"- **LLM Model**: `{manifest.get('llm_model')}`")
        lines.append(f"- **Thinking Mode**: `{manifest.get('thinking_mode')}`")
        lines.append(f"- **Retriever Checkpoint**: `{manifest.get('retriever_checkpoint')}`")
        lines.append(f"- **Code Version**: `{manifest.get('code_version')}`")
    if summary:
        lines.append(f"- **Episodes**: `{summary.get('num_episodes')}` (Tasks: `{summary.get('num_tasks')}`)")
        lines.append(
            f"- **TGC**: `{_fmt_float(summary.get('TGC'))}` | "
            f"**SGC**: `{_fmt_float(summary.get('SGC'))}` | "
            f"**UnitPass**: `{_fmt_float(summary.get('UnitPass'))}`"
        )
        lines.append(
            f"- **Avg Steps**: `{_fmt_float(summary.get('avg_steps'), 2)}` | "
            f"**Avg Total Tokens**: `{_fmt_float(summary.get('avg_total_tokens'), 1)}` | "
            f"**Avg Latency (s)**: `{_fmt_float(summary.get('avg_latency'), 2)}`"
        )
    lines.append("")

    if not selected:
        lines.append("_No episodes matched the selection criteria._")
        lines.append("")
    else:
        for idx, (label, ev) in enumerate(selected, start=1):
            ep_id = str(ev.get("episode_id") or "")
            ep = episodes.get(ep_id, {})
            task_id = ev.get("task_id") or ep.get("task_id")
            strategy = ev.get("strategy_name") or ep.get("strategy_name") or "default"
            seed = ev.get("seed") if ev.get("seed") is not None else ep.get("seed")

            lines.append(f"## Episode {idx} [{label}]: `{task_id}` (`{ep_id}`)")
            lines.append("")
            lines.append(f"- **Strategy / Seed**: `{strategy}` / `{seed}`")
            lines.append(
                f"- **Outcome**: `task_success={ev.get('task_success')}`, "
                f"`passed_tests={ev.get('passed_tests')}/{ev.get('total_tests')}`, "
                f"`termination_reason={ev.get('termination_reason')}`"
            )
            lines.append(
                f"- **Cost & Reward**: `total_steps={ev.get('total_steps')}`, "
                f"`total_tokens={ev.get('total_tokens')}`, "
                f"`total_latency={_fmt_float(ev.get('total_latency'), 2)}s`, "
                f"`episode_reward={_fmt_float(ev.get('episode_reward'))}`"
            )
            instruction = ep.get("instruction") or ""
            if instruction:
                lines.append("")
                lines.append("**Instruction**:")
                lines.append(f"> {instruction}")
            lines.append("")

            ep_steps = sorted(
                steps_by_ep.get(ep_id, []),
                key=lambda s: int(s.get("step_id", 0)),
            )
            for st in ep_steps:
                sid = int(st.get("step_id", 0))
                rew = rewards_by_ep_step.get((ep_id, sid), {})
                calls = sorted(
                    calls_by_ep_step.get((ep_id, sid), []),
                    key=lambda c: int(c.get("call_index", 0)),
                )
                lines.append(f"### Step {sid}")
                lines.append("")
                lines.append(
                    f"- **Selected Tools**: `{st.get('selected_tool_ids')}` "
                    f"(`selection_type={st.get('selection_type')}`, "
                    f"`joint_log_prob={_fmt_float(st.get('joint_action_log_prob'))}`)"
                )
                lines.append(
                    f"- **LLM**: `finish_reason={st.get('finish_reason')}`, "
                    f"`in={st.get('input_tokens')}`, `out={st.get('output_tokens')}`, "
                    f"`reasoning={st.get('reasoning_tokens')}`, "
                    f"`latency={_fmt_float(st.get('latency'), 2)}s`"
                )
                if rew:
                    lines.append(f"- **Step Reward**: `{_fmt_float(rew.get('step_reward'))}`")

                code = str(st.get("executed_code") or st.get("generated_code") or "").strip()
                if code:
                    lines.append("")
                    lines.append("```python")
                    lines.append(code)
                    lines.append("```")

                if calls:
                    lines.append("")
                    lines.append("| # | Tool ID | Success | Error | Retrieved This Step | Visible |")
                    lines.append("|---:|---|---|---|---|---|")
                    for c in calls:
                        err = c.get("error_type") or ""
                        if c.get("error_message"):
                            err = f"{err}: {_truncate_str(str(c['error_message']), 80)}" if err else _truncate_str(str(c["error_message"]), 80)
                        lines.append(
                            f"| {c.get('call_index')} | `{c.get('tool_id')}` | "
                            f"{c.get('success')} | {err} | "
                            f"{c.get('retrieved_current_step')} | {c.get('visible_at_call')} |"
                        )

                obs = str(st.get("observation") or st.get("execution_output") or "").strip()
                if obs:
                    lines.append("")
                    lines.append("**Observation**:")
                    lines.append("```text")
                    lines.append(_truncate_str(obs, 1000))
                    lines.append("```")
                tb = str(st.get("traceback") or "").strip()
                if tb:
                    lines.append("")
                    lines.append("**Traceback**:")
                    lines.append("```text")
                    lines.append(_truncate_str(tb, 1000))
                    lines.append("```")
                lines.append("")

    _atomic_write_text(out_path, "\n".join(lines).rstrip() + "\n")
    return out_path


__all__ = [
    "DEFAULT_REWARD_CONFIG",
    "TrajectoryRunWriter",
    "build_tool_catalog_payload",
    "collect_manifest",
    "compute_run_summary",
    "export_readable_episodes",
    "recompute_causal_rewards",
    "reconstruct_step_messages",
    "safe_json_value",
    "sample_plackett_luce_step",
    "sanitize_sensitive_dict",
]
