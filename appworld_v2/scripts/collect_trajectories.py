#!/usr/bin/env python3
"""AppWorld v2 统一评测与多策略全量轨迹采集脚本。

核心特性：
1. 严格对齐 `实验说明todo.md` 第 3 节（3.1–3.6）与第 4 节（9 文件落盘）规范。
2. 支持 4 种检索模式：`unified_e2e`、`phase2_guided`、`phase1_gru`、`frozen_static`。
3. 支持单策略与多策略采集（`--collection-plan single|train270`），通过
   `sample_plackett_luce_step` 精确记录探索槽无放回采样的掩码、条件概率与联合对数概率。
4. 支持 `spawn` 多进程并发、主进程统一顺序落盘、`--resume` 断点续跑幂等与孤儿行清理。
5. 对 `torch` / `numpy` / `freezegun` 采用安全可选导入，使 `run_episode_and_collect`
   可在无 PyTorch 的纯 Python 3.9+ Mock 单元测试中直接导入与执行。
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

try:
    import freezegun

    freezegun.configure(
        extend_ignore_list=[
            "torch",
            "numpy",
            "transformers",
            "huggingface_hub",
            "tokenizers",
            "openai",
            "httpx",
            "httpcore",
            "anyio",
            "h11",
            "h2",
            "ssl",
            "urllib3",
            "certifi",
            "requests",
            "idna",
            "sniffio",
            "selectors",
            "select",
            "socket",
            "asyncio",
            "threading",
        ]
    )
except ImportError:
    freezegun = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_env_root = os.environ.get("PROJECT_ROOT")
if _env_root:
    ROOT = Path(_env_root).resolve()
else:
    ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APPWORLD_SRC = ROOT / "external" / "SAGE" / "appworld" / "src"
if str(APPWORLD_SRC) not in sys.path:
    sys.path.insert(0, str(APPWORLD_SRC))

from appworld_v2.llm_client import (  # noqa: E402
    GeminiCodeClient,
    extract_python_code,
    load_provider_key_pool,
)
from appworld_v2.trajectory_logger import (  # noqa: E402
    DEFAULT_REWARD_CONFIG,
    TrajectoryRunWriter,
    build_tool_catalog_payload,
    collect_manifest,
    export_readable_episodes,
    recompute_causal_rewards,
    safe_json_value,
    sample_plackett_luce_step,
)

# ---------------------------------------------------------------------------
# Constants & Prompts
# ---------------------------------------------------------------------------
DEFAULT_STORE = ROOT / "appworld_v2" / "data_store"
DEFAULT_PHASE1_CKPT = (
    DEFAULT_STORE / "4_runs" / "phase1_longtail_ablation" / "logit_adj_0.5_best.pt"
)
DEFAULT_PHASE2_CKPT = (
    DEFAULT_STORE / "4_runs" / "phase2_logitadj_guided_rl" / "best_model.pt"
)
DEFAULT_CACHE = DEFAULT_STORE / "3_caches" / "qwen3_emb_0.6b" / "embeddings.npz"
DEFAULT_SPLIT = DEFAULT_STORE / "2_splits" / "appworld_official_train90_dev57.json"
DEFAULT_APPWORLD_ROOT = ROOT / "external" / "SAGE" / "appworld"
DEFAULT_APPWORLD_DATA = DEFAULT_APPWORLD_ROOT / "data"

ONLINE_FEAT_DIM = 6
SUPPORTED_RETRIEVER_MODES = ("unified_e2e", "phase2_guided", "phase1_gru", "frozen_static", "decoupled_dep")
SUPPORTED_PROMPT_PROFILES = ("default", "qwen4_v1", "qwen4_guided")

SYSTEM_PROMPT = """You are an autonomous Python coding agent operating inside the AppWorld sandbox.
You solve user tasks by calling app APIs through the pre-defined `apis` object and printing/inspecting outputs.

Rules:
1. Respond with ONLY ONE executable ```python ... ``` code block per turn. Do not include any prose outside the code block.
2. Always call `print(apis.supervisor.show_profile())` and `print(apis.supervisor.show_account_passwords())` when you need the user's identity or app login credentials.
3. Prefer the Top-8 retrieved API docs provided in the current turn. Use exact parameter names and types.
4. Once the task is finished, you MUST call `apis.supervisor.complete_task(answer=...)` (pass `answer=None` if no explicit return value is requested).
5. This is NOT a Jupyter notebook: bare expressions produce NO output. ALWAYS wrap API calls or variables in `print(...)` to inspect results (e.g., `print(apis.supervisor.show_profile())`)."""

QWEN4_V1_SYSTEM_PROMPT = """You are an autonomous Python coding agent operating inside the AppWorld sandbox.
You solve user tasks by calling app APIs through the pre-defined `apis` object and printing/inspecting outputs.

Strict Rules:
1. Output Format: Respond with ONLY ONE executable ```python ... ``` code block per turn. Do NOT include any prose or explanation outside the code block.
2. Persistent REPL & Always Print: Variables persist across turns, so do NOT re-login or re-fetch data you already stored. This is NOT a Jupyter notebook: bare expressions produce NO output. ALWAYS wrap results in `print(...)`, but keep prints concise (e.g. `print(len(items), items[:2])` or only needed fields—never dump huge raw lists). Do NOT import restricted modules like `inspect`.
3. Credentials & Authentication First:
   - Call `print(apis.supervisor.show_profile())` and `print(apis.supervisor.show_account_passwords())` once early to get user info and app passwords.
   - Most apps require `access_token = apis.<app>.login(username=..., password=...)["access_token"]`. Save tokens in variables and reuse them in later turns.
4. Exact API Docs: Prefer the Top-8 retrieved API docs provided in the current turn (and previously shown docs). Match exact app names, API names, parameter names, and types.
5. Safe Pagination (`page_limit=20` max): AppWorld list/search APIs enforce `page_limit <= 20` (values like 50/100 return a validation error dict). Always paginate with `page_index = 0, 1, 2, ...` and `page_limit=20`, and check `if not isinstance(batch, list): print("ERR:", batch); break` before extending results.
6. Safe Mutations & Error Recovery: Inspect outputs before mutating state, and never repeat already-completed write actions. If an error occurs, read the traceback/error dict and fix the root cause instead of repeating the same failing call.
7. CRITICAL — `apis.supervisor.complete_task(answer=...)` Format:
   - Action-only tasks (no question asked; only asked to perform actions like send/pay/update/delete/order): you MUST call `apis.supervisor.complete_task(answer=None)`. NEVER pass a summary sentence like `answer="Done, I sent..."`!
   - Question / count / lookup tasks (e.g. "How many...", "What is...", "Who..."): pass ONLY the bare exact value (e.g. `answer=39` or `answer="39"` or `answer="Alice Smith"`). NEVER wrap it in a sentence or explanation (BAD: `answer="There are 39 songs..."`; GOOD: `answer=39`).
   - Verify all requirements in the Task Instruction before calling `complete_task`."""


def _resolve_prompt_profile(prompt_profile: str | None) -> str:
    prof = (prompt_profile or "default").strip().lower()
    if prof not in SUPPORTED_PROMPT_PROFILES:
        raise ValueError(
            f"Unsupported prompt_profile={prompt_profile!r}; "
            f"expected one of {SUPPORTED_PROMPT_PROFILES}"
        )
    return prof


def _get_system_prompt(prompt_profile: str) -> str:
    prof = _resolve_prompt_profile(prompt_profile)
    if prof == "default":
        return SYSTEM_PROMPT
    if prof in ("qwen4_v1", "qwen4_guided"):
        return QWEN4_V1_SYSTEM_PROMPT
    raise ValueError(f"Unhandled prompt_profile={prof!r}")


def _build_step_user_message(
    *,
    prompt_profile: str,
    step_id: int,
    max_steps: int,
    instruction: str,
    selected_tool_ids: list[str],
    docs_text: str,
) -> str:
    prof = _resolve_prompt_profile(prompt_profile)
    if prof == "default":
        if step_id == 0:
            return (
                f"Task Instruction:\n{instruction}\n\n"
                f"Retrieved Top-{len(selected_tool_ids)} API Docs (Step {step_id}):\n{docs_text}\n\n"
                "Write your first Python code block:"
            )
        return (
            f"Refreshed Top-{len(selected_tool_ids)} API Docs (Step {step_id}):\n{docs_text}\n\n"
            "Based on the previous execution output and the refreshed docs above, "
            "write the next Python code block:"
        )

    remaining_steps = int(max_steps) - int(step_id)
    if step_id == 0:
        return (
            f"Task Instruction:\n{instruction}\n\n"
            f"Budget: Step 1/{max_steps} ({remaining_steps} steps remaining).\n\n"
            f"Retrieved Top-{len(selected_tool_ids)} API Docs (Step {step_id}):\n{docs_text}\n\n"
            "Start with ONLY ONE ```python ... ``` code block. "
            "Inspect user profile/passwords if needed, and ALWAYS use `print(...)` to view outputs."
        )

    urgency = ""
    if remaining_steps <= 3:
        urgency = (
            f"\n[Step Budget Warning] Only {remaining_steps} step(s) left. "
            "Finish remaining required actions, verify results, and call "
            "`apis.supervisor.complete_task(answer=...)` soon."
        )
    return (
        f"Budget: Step {step_id + 1}/{max_steps} ({remaining_steps} steps remaining).{urgency}\n\n"
        f"Refreshed Top-{len(selected_tool_ids)} API Docs (Step {step_id}):\n{docs_text}\n\n"
        "Based on the previous execution output and the refreshed docs above, "
        "write ONLY ONE ```python ... ``` code block (remember to `print(...)` anything you need to inspect):"
    )


def _build_execution_feedback(
    *,
    prompt_profile: str,
    step_id: int,
    obs_text: str,
    tb_str: str | None,
) -> str:
    prof = _resolve_prompt_profile(prompt_profile)
    if prof == "default":
        return f"Execution Output (Block {step_id}):\n{obs_text}"

    if tb_str is not None:
        return (
            f"Execution Output (Block {step_id}, ERROR):\n{obs_text}\n\n"
            "[Error Recovery] The code above raised an error. Carefully read the traceback "
            "and check exact parameter names/types or `access_token` login requirements in the API docs "
            "before writing your corrected code block."
        )
    if not obs_text.strip():
        return (
            f"Execution Output (Block {step_id}, OK - EMPTY STDOUT):\n(no output printed)\n\n"
            "[Reminder] Bare expressions produce no output. Wrap API calls or variables in `print(...)` "
            "if you need to inspect their values."
        )
    return f"Execution Output (Block {step_id}, OK):\n{obs_text}"

_CONTEXT_OVERFLOW_PATTERNS = (
    "context_length",
    "context length",
    "maximum context",
    "max_model_len",
    "context window",
    "too many tokens",
    "prompt is too long",
    "exceeds the maximum",
    "token limit",
    "max_tokens is too large",
)


def _truncate_text(text: str, max_chars: int = 1500) -> tuple[str, bool]:
    """截断过长的执行输出并返回 (text, was_truncated)。"""
    if len(text) <= max_chars:
        return text, False
    return text[: max_chars - 15] + "\n...[truncated]", True


def _is_context_overflow_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(pat in msg for pat in _CONTEXT_OVERFLOW_PATTERNS)


def _extract_traceback(exec_output: str) -> str | None:
    if not exec_output:
        return None
    marker = "Traceback (most recent call last):"
    idx = exec_output.find(marker)
    if idx != -1:
        return exec_output[idx:]
    if "Execution failed" in exec_output or "SyntaxError:" in exec_output:
        return exec_output
    return None


def _slugify_model_name(model_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", (model_name or "unknown").strip())
    slug = slug.strip("_") or "unknown"
    return slug.lower()


def _extract_unit_test_results(eval_res: Any, eval_dict: dict[str, Any]) -> Any:
    """尽量完整地提取逐项单元测试结果。"""
    if "unit_test_results" in eval_dict and eval_dict["unit_test_results"] is not None:
        return safe_json_value(eval_dict["unit_test_results"])
    if hasattr(eval_res, "unit_test_results") and getattr(eval_res, "unit_test_results") is not None:
        return safe_json_value(getattr(eval_res, "unit_test_results"))

    passes = eval_dict.get("passes")
    failures = eval_dict.get("failures")
    if isinstance(passes, list) or isinstance(failures, list):
        items: list[dict[str, Any]] = []
        for idx, p_item in enumerate(passes or []):
            items.append(
                {
                    "test_id": f"pass_{idx}",
                    "passed": True,
                    "detail": safe_json_value(p_item),
                }
            )
        for idx, f_item in enumerate(failures or []):
            items.append(
                {
                    "test_id": f"fail_{idx}",
                    "passed": False,
                    "detail": safe_json_value(f_item),
                }
            )
        return items

    return safe_json_value(eval_dict) if eval_dict else []


def _parse_key_indices(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return out or None


def _parse_int_list(raw: str) -> list[int]:
    out = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not out:
        raise ValueError(f"Expected non-empty comma-separated integers, got: {raw!r}")
    return out


# ---------------------------------------------------------------------------
# TrajectoryRetrieverAdapter
# ---------------------------------------------------------------------------

class TrajectoryRetrieverAdapter:
    """统一封装 4 种检索模式并输出完整 TODO 3.3 字段的在线检索适配器。

    支持模式：
    - `unified_e2e`: `UnifiedGuidedE2ERetriever` (`head_type="guided"`) 或
      `UnifiedDynamicRetriever` (`head_type="res_mlp"`)
    - `phase2_guided`: Phase 1 `FlatStepRetriever` + `GuidedResidualHead`
    - `phase1_gru`: Phase 1 `FlatStepRetriever`（无残差重排，rerank_logits=0）
    - `frozen_static`: 冻结文本向量余弦检索（无残差重排，rerank_logits=0）
    """

    def __init__(
        self,
        *,
        retriever_mode: str = "unified_e2e",
        base_retriever: Any | None = None,
        model: Any | None = None,
        guided_head: Any | None = None,
        head_type: str = "guided",
        checkpoint_path: str | Path | None = None,
        init_phase2_ckpt: str | Path | None = None,
        init_unified_ckpt: str | Path | None = None,
        cache_path: str | Path | None = None,
        data_store: str | Path = DEFAULT_STORE,
        appworld_data: str | Path = DEFAULT_APPWORLD_DATA,
        device: str | Any = "cpu",
        anchor_k: int = 4,
        pool_k: int = 32,
        seen_penalty: float = 5.0,
        prior_temp: float = 1.0,
        policy_version: str = "eval",
        omit_full_logits: bool = False,
        hybrid_zs_k: int = 16,
        hybrid_zs_source: str = "card_raw_mix",
        hybrid_zs_app_cap: int = 8,
        hybrid_zs_skip_seen: bool = True,
        top8_zs_reserve_k: int = 0,
        anchor_type: str = "blend",
        dep_npz_path: str | Path | None = None,
        dep_schema_path: str | Path | None = None,
    ) -> None:
        if retriever_mode not in SUPPORTED_RETRIEVER_MODES:
            raise ValueError(
                f"Unsupported retriever_mode={retriever_mode!r}; "
                f"expected one of {SUPPORTED_RETRIEVER_MODES}"
            )
        if torch is None or np is None:
            raise RuntimeError(
                "TrajectoryRetrieverAdapter requires PyTorch and NumPy to be installed."
            )

        self.retriever_mode = retriever_mode
        self.head_type = head_type
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.anchor_k = int(anchor_k)
        self.pool_k = int(pool_k)
        self.seen_penalty = float(seen_penalty)
        self.prior_temp = float(prior_temp)
        self.policy_version = str(policy_version)
        self.omit_full_logits = bool(omit_full_logits)

        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.init_phase2_ckpt = str(init_phase2_ckpt) if init_phase2_ckpt else None
        self.init_unified_ckpt = str(init_unified_ckpt) if init_unified_ckpt else None
        self.hybrid_zs_k = int(hybrid_zs_k)
        self.hybrid_zs_source = str(hybrid_zs_source)
        self.hybrid_zs_app_cap = int(hybrid_zs_app_cap)
        self.hybrid_zs_skip_seen = bool(hybrid_zs_skip_seen)
        self.top8_zs_reserve_k = max(0, int(top8_zs_reserve_k))
        self.anchor_type = str(anchor_type)
        self.dep_cache = None
        self.dep_model_cfg: dict[str, Any] = {}

        # 延迟导入依赖 PyTorch 的模块
        from appworld_v2.models import encode_return_features_vec  # noqa: PLC0415
        from appworld_v2.retriever_runtime import OnlineStepRetriever  # noqa: PLC0415
        from appworld_v2.unified_e2e_model import (  # noqa: PLC0415
            GuidedResidualHead,
            UnifiedDynamicRetriever,
            UnifiedGuidedE2ERetriever,
        )

        self._encode_return_features_vec = encode_return_features_vec

        # 1. 构建或复用底层基础检索器（词表、向量缓存、历史事件管理）
        if base_retriever is not None:
            self.base = base_retriever
        else:
            if retriever_mode in ("phase1_gru", "phase2_guided"):
                base_ckpt = checkpoint_path or DEFAULT_PHASE1_CKPT
                self.base = OnlineStepRetriever(
                    mode="gru_full",
                    checkpoint_path=base_ckpt,
                    cache_path=cache_path,
                    data_store=data_store,
                    appworld_data=appworld_data,
                    device=str(self.device),
                )
            else:
                self.base = OnlineStepRetriever(
                    mode="frozen_static",
                    checkpoint_path=None,
                    cache_path=cache_path,
                    data_store=data_store,
                    appworld_data=appworld_data,
                    device=str(self.device),
                )

        # 2. 构建或复用策略模型 / 残差头
        self.model: Any | None = model
        self.guided_head: Any | None = guided_head

        if retriever_mode == "unified_e2e":
            if self.model is None:
                eff_head_type = "guided" if init_phase2_ckpt else head_type
                self.head_type = eff_head_type
                if eff_head_type == "guided":
                    self.model = UnifiedGuidedE2ERetriever(
                        anchor_k=self.anchor_k,
                        pool_k=self.pool_k,
                        prior_temp=self.prior_temp,
                        seen_penalty=self.seen_penalty,
                    ).to(self.device)
                else:
                    self.model = UnifiedDynamicRetriever(
                        anchor_k=self.anchor_k,
                        pool_k=self.pool_k,
                        seen_penalty=self.seen_penalty,
                    ).to(self.device)

                if init_unified_ckpt:
                    u_ck = torch.load(
                        Path(init_unified_ckpt), map_location=self.device, weights_only=False
                    )
                    u_sd = u_ck.get("model_state_dict", u_ck)
                    self.model.load_state_dict(u_sd, strict=True)
                elif init_phase2_ckpt:
                    self.model.load_from_phase2_ckpt(str(init_phase2_ckpt), device=str(self.device))
                elif checkpoint_path:
                    ck = torch.load(
                        Path(checkpoint_path), map_location=self.device, weights_only=False
                    )
                    if "head_state_dict" in ck and hasattr(self.model, "load_from_phase2_ckpt"):
                        self.model.load_from_phase2_ckpt(str(checkpoint_path), device=str(self.device))
                    elif "model_state_dict" in ck:
                        missing, unexpected = self.model.load_state_dict(
                            ck["model_state_dict"], strict=False
                        )
                        if unexpected:
                            raise RuntimeError(
                                f"Unexpected keys loading unified ckpt {checkpoint_path}: {unexpected}"
                            )
                    else:
                        self.model.load_state_dict(ck, strict=False)
            self.model.to(self.device)
            self.model.eval()

        elif retriever_mode == "phase2_guided":
            p2_path = init_phase2_ckpt or checkpoint_path or DEFAULT_PHASE2_CKPT
            if self.guided_head is None:
                ck = torch.load(Path(p2_path), map_location=self.device, weights_only=False)
                if "model_state_dict" in ck and getattr(self.base, "model", None) is not None:
                    self.base.model.load_state_dict(ck["model_state_dict"], strict=True)
                    self.base.model.eval()
                d_model = int(getattr(getattr(self.base, "model", None), "d_model", 256))
                emb_dim = int(self.base.all_api_vecs.size(1))
                self.guided_head = GuidedResidualHead(
                    d_model=d_model,
                    emb_dim=emb_dim,
                    exec_feat_dim=ONLINE_FEAT_DIM,
                    prior_temp=self.prior_temp,
                    seen_penalty=self.seen_penalty,
                ).to(self.device)
                head_sd = ck.get("head_state_dict")
                if head_sd is None:
                    raise KeyError(
                        f"phase2_guided checkpoint {p2_path} missing 'head_state_dict' "
                        f"(keys={list(ck.keys())})"
                    )
                self.guided_head.load_state_dict(head_sd, strict=True)
            self.guided_head.to(self.device)
            self.guided_head.eval()

        elif retriever_mode == "phase1_gru":
            if getattr(self.base, "model", None) is not None:
                self.base.model.eval()

        elif retriever_mode == "decoupled_dep":
            from appworld_v2.decoupled_dep_model import DecoupledDependencyRetriever  # noqa: PLC0415
            from appworld_v2.scripts.train_decoupled_dep import StructuredCache  # noqa: PLC0415

            npz_p = Path(
                dep_npz_path
                or (Path(data_store) / "3_caches" / "qwen3_emb_0.6b" / "embeddings_structured_io.npz")
            )
            sch_p = Path(
                dep_schema_path
                or (Path(data_store) / "3_caches" / "qwen3_emb_0.6b" / "api_io_schema.json")
            )
            self.dep_cache = StructuredCache(npz_p, sch_p, anchor_type=self.anchor_type)
            ckpt_p = init_unified_ckpt or checkpoint_path
            if self.model is None:
                ckpt_obj = (
                    torch.load(Path(ckpt_p), map_location=self.device, weights_only=False)
                    if ckpt_p
                    else None
                )
                sd = ckpt_obj.get("model_state_dict", ckpt_obj) if ckpt_obj is not None else None
                mcfg = dict(ckpt_obj.get("model_cfg") or {}) if isinstance(ckpt_obj, dict) else {}
                self.dep_model_cfg = mcfg
                dep_dim = int(mcfg.get("dep_feat_dim") or (sd["dep_feat_proj.0.weight"].shape[1] if (sd and "dep_feat_proj.0.weight" in sd) else 18))
                hidden_dim = int(mcfg.get("hidden_dim") or (sd["ev_api_proj.0.weight"].shape[0] if (sd and "ev_api_proj.0.weight" in sd) else 128))
                self.model = DecoupledDependencyRetriever(
                    emb_dim=int(self.dep_cache.api_anchor_np.shape[1]),
                    hidden_dim=hidden_dim,
                    zs_scale=20.0,
                    seen_penalty=self.seen_penalty,
                    dep_feat_dim=dep_dim,
                    backbone=str(mcfg.get("backbone", "gru")),
                    disable_t0_gate=bool(mcfg.get("disable_t0_gate", False)),
                    disable_api_in=bool(mcfg.get("disable_api_in", False)),
                    trainable_api_proj=bool(mcfg.get("trainable_api_proj", False)),
                ).to(self.device)
                if sd is not None:
                    self.model.load_state_dict(sd, strict=True)
            self.model.to(self.device)
            self.model.eval()

        # 在线交互状态
        self._step_counter = 0
        self.seen_counts: dict[str, int] = {}
        self.called_counts: dict[str, int] = {}
        self.last_failed: dict[str, bool] = {}
        self.last_app: str | None = None

    @property
    def api_ids(self) -> list[str]:
        return list(self.base.api_ids)

    @property
    def compact_docs(self) -> dict[str, str]:
        return dict(getattr(self.base, "compact_docs", {}))

    def retriever_config(self) -> dict[str, Any]:
        return {
            "retriever_mode": self.retriever_mode,
            "head_type": self.head_type,
            "anchor_k": self.anchor_k,
            "pool_k": self.pool_k,
            "seen_penalty": self.seen_penalty,
            "prior_temp": self.prior_temp,
            "policy_version": self.policy_version,
            "omit_full_logits": self.omit_full_logits,
            "checkpoint_path": self.checkpoint_path,
            "init_phase2_ckpt": self.init_phase2_ckpt,
            "init_unified_ckpt": self.init_unified_ckpt,
            "hybrid_zs_k": self.hybrid_zs_k,
            "hybrid_zs_source": self.hybrid_zs_source,
            "hybrid_zs_app_cap": self.hybrid_zs_app_cap,
            "hybrid_zs_skip_seen": self.hybrid_zs_skip_seen,
            "top8_zs_reserve_k": self.top8_zs_reserve_k,
            "anchor_type": self.anchor_type,
        }

    def reset(self, task_id: str) -> None:
        self.base.reset(task_id)
        self._step_counter = 0
        self.seen_counts = {}
        self.called_counts = {}
        self.last_failed = {}
        self.last_app = None

    def record_event(
        self,
        api_id: str,
        input_kwargs: Any,
        response: Any,
        *,
        success: bool = True,
        error_type: str | None = None,
    ) -> dict[str, Any] | None:
        rec = self.base.record_event(
            api_id,
            input_kwargs,
            response,
            success=success,
            error_type=error_type,
        )
        if rec is not None:
            self.called_counts[api_id] = self.called_counts.get(api_id, 0) + 1
            self.last_failed[api_id] = not success
            self.last_app = api_id.split(".", 1)[0]
        return rec

    def get_history_snapshot(self) -> list[dict[str, Any]]:
        return self.base.get_history_snapshot()

    def get_state_features_snapshot(self) -> dict[str, Any]:
        """返回当前检索前状态特征快照，便于离线状态重建。"""
        return {
            "retriever_mode": self.retriever_mode,
            "step_index": self._step_counter,
            "history_len": len(getattr(self.base, "history_events", [])),
            "seen_counts": dict(self.seen_counts),
            "called_counts": dict(self.called_counts),
            "last_failed": dict(self.last_failed),
            "last_app": self.last_app,
            "anchor_k": self.anchor_k,
            "pool_k": self.pool_k,
            "seen_penalty": self.seen_penalty,
            "prior_temp": self.prior_temp,
        }

    def format_docs(self, api_ids: list[str]) -> str:
        return self.base.format_docs(api_ids)

    def _build_online_features(
        self, rem_apis: list[str], rem_priors: list[float]
    ) -> tuple[Any, Any]:
        """严格复用 6 维在线特征与 seen_mask 构造逻辑。"""
        feats = np.zeros((len(rem_apis), ONLINE_FEAT_DIM), dtype=np.float32)
        seen_mask = np.zeros((len(rem_apis),), dtype=np.float32)
        for i, (api, prior) in enumerate(zip(rem_apis, rem_priors)):
            sc = self.seen_counts.get(api, 0)
            cc = self.called_counts.get(api, 0)
            lf = 1.0 if self.last_failed.get(api, False) else 0.0
            app = api.split(".", 1)[0]
            same_app = 1.0 if (self.last_app is not None and app == self.last_app) else 0.0
            feats[i, 0] = float(prior) / 20.0
            feats[i, 1] = min(1.0, float(sc) / 3.0)
            feats[i, 2] = 1.0 if sc == 0 else 0.0
            feats[i, 3] = min(1.0, float(cc) / 3.0)
            feats[i, 4] = lf
            feats[i, 5] = same_app
            seen_mask[i] = 1.0 if sc > 0 else 0.0
        return feats, seen_mask

    def _encode_history_tensors(
        self, task_id: str, recent: list[dict[str, Any]]
    ) -> tuple[Any, Any, Any, Any]:
        api_vecs = self.base.all_api_vecs.to(self.device)
        emb_dim = api_vecs.size(1)
        t_idx = self.base.task_id_to_idx[task_id]
        task_vec_t = torch.from_numpy(
            np.asarray(self.base.task_vecs_np[t_idx : t_idx + 1], dtype=np.float32)
        ).to(self.device)
        cur_l = len(recent)
        hist_lens = torch.tensor([cur_l], dtype=torch.long, device=self.device)
        if cur_l == 0:
            h_api = torch.zeros((1, 0, emb_dim), dtype=torch.float32, device=self.device)
            h_ret = torch.zeros((1, 0, 71), dtype=torch.float32, device=self.device)
        else:
            idxs_t = torch.tensor(
                [self.base.api_id_to_idx[ev["api_id"]] for ev in recent],
                dtype=torch.long,
                device=self.device,
            )
            h_api = api_vecs[idxs_t].unsqueeze(0)
            ret_np = np.stack(
                [self._encode_return_features_vec(ev["return_features"]) for ev in recent],
                axis=0,
            )
            h_ret = torch.from_numpy(ret_np).unsqueeze(0).to(self.device)
        return task_vec_t, h_api, h_ret, hist_lens

    def retrieve_step(
        self,
        top_k: int = 8,
        pool_k: int | None = None,
        strategy: str = "greedy",
        temperature: float = 1.0,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """执行单步检索与无放回选择，返回完整 TODO 3.3 决策字典。"""
        if self.base.current_task_id is None:
            raise RuntimeError("Call reset(task_id) before retrieve_step()")
        if strategy not in ("greedy", "guided_sampling"):
            raise ValueError(f"Unsupported strategy={strategy!r}; expected 'greedy' or 'guided_sampling'")

        eff_pool_k = int(pool_k or self.pool_k)
        self._step_counter += 1
        task_id = str(self.base.current_task_id)
        recent = list(self.base.history_events[-256:])
        api_vecs = self.base.all_api_vecs.to(self.device)

        with torch.no_grad():
            state = None
            all_api_h = None

            if self.retriever_mode == "decoupled_dep":
                from appworld_v2.scripts.train_decoupled_dep import (  # noqa: PLC0415
                    _encode_h_tensor,
                    apply_dep_group_ablation,
                    build_hybrid_pool_indices,
                )

                dc = self.dep_cache
                mcfg = self.dep_model_cfg or {}
                t_idx = dc.task_id_to_idx[task_id]
                if getattr(self.model, "trainable_api_proj", False):
                    with torch.no_grad():
                        proj_anc = torch.nn.functional.normalize(
                            self.model.anchor_proj(dc.api_anchor_t.to(self.device)), p=2, dim=-1
                        )
                        t_vec_t = torch.from_numpy(dc.task_vecs_np[t_idx].astype(np.float32)).to(self.device)
                        zs_all_np = (t_vec_t @ proj_anc.T).cpu().numpy() * float(self.model.zs_scale)
                else:
                    zs_all_np = (dc.task_vecs_np[t_idx] @ dc.api_anchor_np.T) * float(self.model.zs_scale)
                zs_card_np = (dc.task_vecs_np[t_idx] @ dc.api_card_np.T) * float(self.model.zs_scale)
                zs_raw_np = (dc.task_vecs_np[t_idx] @ dc.api_raw_np.T) * float(self.model.zs_scale)
                hstate = dc.extract_history_and_state(
                    recent,
                    disable_ret_fields=bool(mcfg.get("disable_ret_fields", False)),
                    use_md5_ret_hash=bool(mcfg.get("use_md5_ret_hash", False)),
                )
                sf_snap = self.get_state_features_snapshot()
                prev_ret_set = {a for a, sc in self.seen_counts.items() if sc > 0}
                all_idxs = list(range(len(dc.api_ids)))
                dep_np, seen_np_all = dc.build_dep_features(all_idxs, zs_all_np, hstate, sf_snap, prev_ret_set)
                ablate_groups = list(mcfg.get("ablate_dep_groups") or [])
                if ablate_groups:
                    dep_np = apply_dep_group_ablation(dep_np, ablate_groups)
                if dep_np.shape[1] > self.model.dep_feat_dim:
                    dep_np = dep_np[:, : self.model.dep_feat_dim]
                h_t, hist_lens = _encode_h_tensor(self.model, dc, {"hstate": hstate}, self.device)
                tot_logits_t, base_logits_t, _ = self.model.score_candidates(
                    h_t,
                    hist_lens,
                    torch.from_numpy(zs_all_np.astype(np.float32)).unsqueeze(0).to(self.device),
                    dc.api_anchor_t.unsqueeze(0).to(self.device),
                    dc.api_in_t.unsqueeze(0).to(self.device),
                    torch.from_numpy(dep_np).unsqueeze(0).to(self.device),
                    torch.from_numpy(seen_np_all).unsqueeze(0).to(self.device),
                )
                full_scores_np = tot_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
                base_all_np = base_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)

                k_pool = min(eff_pool_k, len(dc.api_ids))
                learned_order = np.argsort(-full_scores_np, kind="stable").tolist()

                # Hybrid Pool v2: skip_seen + card/raw mix + per-App quota
                pool_idx_list = build_hybrid_pool_indices(
                    learned_order,
                    zs_card_np,
                    zs_raw_np,
                    dc.api_ids,
                    dc.api_apps,
                    prev_ret_set,
                    k_pool=k_pool,
                    hybrid_zs_k=self.hybrid_zs_k,
                    zs_source=self.hybrid_zs_source,
                    zs_app_cap=self.hybrid_zs_app_cap,
                    zs_skip_seen=self.hybrid_zs_skip_seen,
                )
                pool_score_list = [float(full_scores_np[i]) for i in pool_idx_list]
                pool_apis = [dc.api_ids[i] for i in pool_idx_list]

                ak = min(self.anchor_k, int(top_k), len(pool_apis))
                anchor_idx_list = list(learned_order[:ak])
                anchor_set = set(anchor_idx_list)
                anchor_apis = [dc.api_ids[i] for i in anchor_idx_list]
                rem_idx_list = [i for i in pool_idx_list if i not in anchor_set]
                rem_apis = [dc.api_ids[i] for i in rem_idx_list]
                explore_k = min(int(top_k) - ak, len(rem_apis))

                adjusted_1d = np.asarray([full_scores_np[i] for i in rem_idx_list], dtype=np.float64)
                base_after_1d = np.asarray([base_all_np[i] for i in rem_idx_list], dtype=np.float64)
                rerank_1d = adjusted_1d - base_after_1d
                feats_np = np.zeros((len(rem_apis), ONLINE_FEAT_DIM), dtype=np.float32)
                for rj, aidx in enumerate(rem_idx_list):
                    feats_np[rj, 0] = float(zs_all_np[aidx]) / 20.0
                    feats_np[rj, 1] = float(dep_np[aidx, 12])
                    feats_np[rj, 2] = float(dep_np[aidx, 13])
                    feats_np[rj, 3] = float(dep_np[aidx, 14])
                    feats_np[rj, 4] = float(dep_np[aidx, 15])
                    feats_np[rj, 5] = float(dep_np[aidx, 4])
            else:
                if self.retriever_mode == "unified_e2e":
                    task_vec_t, h_api, h_ret, hist_lens = self._encode_history_tensors(task_id, recent)
                    state = self.model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
                    s_sem, all_api_h = self.model.score_all_apis(state, api_vecs)
                    scores_1d = s_sem.squeeze(0)
                elif self.retriever_mode == "phase2_guided":
                    task_vec_t, h_api, h_ret, hist_lens = self._encode_history_tensors(task_id, recent)
                    state = self.base.model.encode_state(task_vec_t, h_api, h_ret, hist_lens)
                    s_sem = self.base.model(task_vec_t, h_api, h_ret, hist_lens, api_vecs)
                    scores_1d = s_sem.squeeze(0)
                elif self.retriever_mode == "phase1_gru":
                    task_vec_t, h_api, h_ret, hist_lens = self._encode_history_tensors(task_id, recent)
                    s_sem = self.base.model(task_vec_t, h_api, h_ret, hist_lens, api_vecs)
                    scores_1d = s_sem.squeeze(0)
                else:
                    # frozen_static
                    t_idx = self.base.task_id_to_idx[task_id]
                    raw_np = self.base.task_vecs_np[t_idx] @ self.base.api_vecs_np.T
                    scores_1d = torch.from_numpy(np.asarray(raw_np, dtype=np.float32)).to(self.device)

                full_scores_np = scores_1d.detach().cpu().numpy().astype(np.float64)
                k_pool = min(eff_pool_k, int(scores_1d.numel()))
                # 使用稳定降序排序，与 OnlineStepRetriever 完全对齐
                order_np = np.argsort(-full_scores_np, kind="stable")
                pool_idx_list = [int(i) for i in order_np[:k_pool].tolist()]
                pool_score_list = [float(full_scores_np[i]) for i in pool_idx_list]
                pool_apis = [self.base.api_ids[i] for i in pool_idx_list]

                ak = min(self.anchor_k, int(top_k), len(pool_apis))
                anchor_apis = pool_apis[:ak]
                rem_apis = pool_apis[ak:]
                rem_priors = pool_score_list[ak:]
                rem_idx_list = pool_idx_list[ak:]
                explore_k = min(int(top_k) - ak, len(rem_apis))

                feats_np, seen_np = self._build_online_features(rem_apis, rem_priors)

                if len(rem_apis) > 0:
                    if self.retriever_mode == "unified_e2e":
                        cand_idx_t = torch.tensor(rem_idx_list, dtype=torch.long, device=self.device).unsqueeze(0)
                        cand_s_sem_t = torch.tensor(rem_priors, dtype=torch.float32, device=self.device).unsqueeze(0)
                        feats_t = torch.from_numpy(feats_np).unsqueeze(0).to(self.device)
                        seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(self.device)
                        final_logits_t, base_logits_t = self.model.score_candidates(
                            state, all_api_h, api_vecs, cand_idx_t, cand_s_sem_t, feats_t, seen_t
                        )
                        adjusted_1d = final_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
                        base_after_1d = base_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
                        rerank_1d = adjusted_1d - base_after_1d
                    elif self.retriever_mode == "phase2_guided":
                        cand_idx_t = torch.tensor(rem_idx_list, dtype=torch.long, device=self.device)
                        cand_vecs_t = api_vecs[cand_idx_t].unsqueeze(0)
                        cand_s_sem_t = torch.tensor(rem_priors, dtype=torch.float32, device=self.device).unsqueeze(0)
                        feats_t = torch.from_numpy(feats_np).unsqueeze(0).to(self.device)
                        seen_t = torch.from_numpy(seen_np).unsqueeze(0).to(self.device)
                        final_logits_t, base_logits_t = self.guided_head(
                            state, cand_vecs_t, feats_t, cand_s_sem_t, seen_t
                        )
                        adjusted_1d = final_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
                        base_after_1d = base_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float64)
                        rerank_1d = adjusted_1d - base_after_1d
                    else:
                        # phase1_gru / frozen_static: 无残差重排
                        base_after_1d = np.asarray(rem_priors, dtype=np.float64)
                        rerank_1d = np.zeros_like(base_after_1d)
                        adjusted_1d = base_after_1d.copy()
                else:
                    base_after_1d = np.zeros((0,), dtype=np.float64)
                    rerank_1d = np.zeros((0,), dtype=np.float64)
                    adjusted_1d = np.zeros((0,), dtype=np.float64)

        adjusted_logits = [float(x) for x in adjusted_1d.tolist()]
        base_logits_after_penalty = [float(x) for x in base_after_1d.tolist()]
        rerank_logits = [float(x) for x in rerank_1d.tolist()]

        stochastic = strategy == "guided_sampling"
        reserved_zs_apis: list[str] = []
        if self.retriever_mode == "decoupled_dep" and self.top8_zs_reserve_k > 0 and explore_k > 0:
            n_learned = max(0, len(pool_apis) - max(0, self.hybrid_zs_k))
            learned_rem_local = [j for j, a in enumerate(rem_apis) if a in set(pool_apis[:n_learned])]
            zs_rem_local = [j for j, a in enumerate(rem_apis) if a not in set(pool_apis[:n_learned])]
            rk = min(self.top8_zs_reserve_k, explore_k, len(zs_rem_local))
            learned_ek = explore_k - rk
            if learned_ek > 0 and learned_rem_local:
                learned_logits = [adjusted_logits[j] for j in learned_rem_local]
                pl = sample_plackett_luce_step(
                    learned_logits,
                    min(learned_ek, len(learned_rem_local)),
                    temperature=float(temperature),
                    stochastic=stochastic,
                    rng=rng,
                )
                chosen_local = [learned_rem_local[int(i)] for i in pl["chosen_local_indices"]]
                explore_selected = [rem_apis[j] for j in chosen_local]
                # 映射掩码回完整 rem_apis 空间，保持动作记录可重建
                mapped_masks = []
                for sub_m in pl["action_masks"]:
                    full_m = [0] * len(rem_apis)
                    for sub_i, flag in enumerate(sub_m):
                        full_m[learned_rem_local[sub_i]] = 1 if flag else 0
                    mapped_masks.append(full_m)
                pl_masks = mapped_masks
                pl_types = list(pl["selection_types"])
                pl_probs = [float(x) for x in pl["selection_probs"]]
                pl_lps = [float(x) for x in pl["action_log_probs"]]
                pl_joint_lp = float(pl["joint_action_log_prob"])
            else:
                explore_selected = []
                pl_masks = []
                pl_types = []
                pl_probs = []
                pl_lps = []
                pl_joint_lp = 0.0
            chosen_set = set(anchor_apis) | set(explore_selected)
            for j in zs_rem_local:
                if len(reserved_zs_apis) >= rk:
                    break
                aid = rem_apis[j]
                if aid not in chosen_set:
                    reserved_zs_apis.append(aid)
                    chosen_set.add(aid)
            # 若通道 B 可用项不足导致总数不够 explore_k，从剩余 rem_apis 补齐
            if len(explore_selected) + len(reserved_zs_apis) < explore_k:
                for j in sorted(range(len(rem_apis)), key=lambda idx: -adjusted_logits[idx]):
                    if len(explore_selected) + len(reserved_zs_apis) >= explore_k:
                        break
                    aid = rem_apis[j]
                    if aid not in chosen_set:
                        reserved_zs_apis.append(aid)
                        chosen_set.add(aid)
            selected_tool_ids = anchor_apis + explore_selected + reserved_zs_apis
            selection_type = (
                ["deterministic"] * len(anchor_apis)
                + pl_types
                + ["reserved_zs"] * len(reserved_zs_apis)
            )
            selection_probs = [1.0] * len(anchor_apis) + pl_probs + [1.0] * len(reserved_zs_apis)
            action_log_probs = [0.0] * len(anchor_apis) + pl_lps + [0.0] * len(reserved_zs_apis)
            joint_action_log_prob = pl_joint_lp
            action_masks = pl_masks
        else:
            pl = sample_plackett_luce_step(
                adjusted_logits,
                explore_k,
                temperature=float(temperature),
                stochastic=stochastic,
                rng=rng,
            )
            chosen_local = [int(i) for i in pl["chosen_local_indices"]]
            explore_selected = [rem_apis[i] for i in chosen_local]
            selected_tool_ids = anchor_apis + explore_selected
            selection_type = ["deterministic"] * len(anchor_apis) + list(pl["selection_types"])
            selection_probs = [1.0] * len(anchor_apis) + [float(x) for x in pl["selection_probs"]]
            action_log_probs = [0.0] * len(anchor_apis) + [float(x) for x in pl["action_log_probs"]]
            joint_action_log_prob = float(pl["joint_action_log_prob"])
            action_masks = pl["action_masks"]

        for api in selected_tool_ids:
            self.seen_counts[api] = self.seen_counts.get(api, 0) + 1

        retrieval_logits: list[float] | None = (
            None
            if self.omit_full_logits
            else [round(float(x), 6) for x in full_scores_np.tolist()]
        )

        return {
            "candidate_tool_ids": pool_apis,
            "retrieval_logits": retrieval_logits,
            "candidate_scores": [round(float(x), 6) for x in pool_score_list],
            "anchor_tool_ids": anchor_apis,
            "explore_candidate_tool_ids": rem_apis,
            "reserved_zs_tool_ids": reserved_zs_apis,
            "online_features": feats_np.tolist(),
            "rerank_logits": rerank_logits,
            "adjusted_logits": adjusted_logits,
            "base_logits_after_penalty": base_logits_after_penalty,
            "action_mask": action_masks,
            "selected_tool_ids": selected_tool_ids,
            "selection_order": list(selected_tool_ids),
            "selection_type": selection_type,
            "selection_probs": selection_probs,
            "action_log_probs": action_log_probs,
            "joint_action_log_prob": joint_action_log_prob,
            "policy_version": self.policy_version,
            "temperature": float(temperature),
        }


# ---------------------------------------------------------------------------
# Episode runner & trajectory collector (no-torch safe!)
# ---------------------------------------------------------------------------

def _default_world_factory(
    *,
    task_id: str,
    experiment_name: str,
    appworld_root: str | None = None,
) -> Any:
    if appworld_root:
        os.environ["APPWORLD_ROOT"] = str(appworld_root)
    from appworld.environment import AppWorld  # type: ignore  # noqa: PLC0415

    return AppWorld(
        task_id=task_id,
        experiment_name=experiment_name,
        ground_truth_mode="minimal",
        raise_on_failure=False,
        show_api_response_schemas=False,
    )


def run_episode_and_collect(
    *,
    run_id: str,
    episode_id: str,
    task_id: str,
    split: str,
    strategy_name: str,
    seed: int,
    retriever: Any,
    llm: Any,
    experiment_name: str,
    max_steps: int = 12,
    top_k: int = 8,
    pool_k: int = 32,
    sampling_temp: float = 1.0,
    catalog_version: str = "unknown",
    retriever_checkpoint: str | None = None,
    retriever_config: dict[str, Any] | None = None,
    environment_version: str | None = None,
    code_version: str | None = None,
    reward_config: dict[str, Any] | None = None,
    prompt_profile: str = "default",
    appworld_root: str | None = None,
    world_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """执行单个完整 Episode，采集 TODO 3.1–3.6 全量轨迹字段并返回 EpisodeBundle。"""
    eff_prompt_profile = _resolve_prompt_profile(prompt_profile)
    retriever.reset(task_id)
    rng = random.Random(int(seed))
    eff_reward_config = dict(DEFAULT_REWARD_CONFIG)
    if reward_config:
        eff_reward_config.update(reward_config)

    if retriever_config is None and hasattr(retriever, "retriever_config"):
        retriever_config = retriever.retriever_config()

    generation_cfg = (
        llm.generation_config()
        if hasattr(llm, "generation_config") and callable(llm.generation_config)
        else {}
    )
    llm_model = str(getattr(llm, "model", generation_cfg.get("model", "unknown")))
    thinking_mode = getattr(llm, "thinking_mode", generation_cfg.get("thinking_mode"))

    t_ep0 = time.monotonic()

    steps: list[dict[str, Any]] = []
    api_calls: list[dict[str, Any]] = []

    seen_docs_in_dialog: set[str] = set()
    first_retrieved_step_map: dict[str, int] = {}
    last_retrieved_step_map: dict[str, int] = {}
    called_tools_history: list[str] = []

    prev_action: dict[str, Any] | None = None
    prev_observation: str | None = None
    prev_error: str | None = None

    total_input_tokens = 0
    total_output_tokens = 0
    total_reasoning_tokens = 0
    has_reasoning_tokens = False
    total_llm_latency = 0.0

    context_overflow = False
    llm_error = False
    task_completed_flag = False
    termination_reason = "max_steps"

    if world_factory is not None:
        world_cm = world_factory(task_id=task_id, experiment_name=experiment_name)
    else:
        world_cm = _default_world_factory(
            task_id=task_id,
            experiment_name=experiment_name,
            appworld_root=appworld_root,
        )

    with world_cm as world:
        instruction = str(world.task.instruction)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _get_system_prompt(eff_prompt_profile)}
        ]
        last_sent_msg_count = 0

        original_request = world.requester.request
        step_raw_events: list[dict[str, Any]] = []

        def hooked_request(_app_name: str, _api_name: str, *args: Any, **kwargs: Any) -> Any:
            req_copy = copy.deepcopy(kwargs)
            full_api = f"{_app_name}.{_api_name}"
            t_call0 = time.monotonic()
            try:
                resp = original_request(_app_name, _api_name, *args, **kwargs)
                elapsed = round(time.monotonic() - t_call0, 6)
                step_raw_events.append(
                    {
                        "app_name": str(_app_name),
                        "api_name": str(_api_name),
                        "tool_id": full_api,
                        "arguments": req_copy,
                        "result": resp,
                        "success": True,
                        "error_type": None,
                        "error_message": None,
                        "execution_time": elapsed,
                    }
                )
                return resp
            except Exception as exc:
                elapsed = round(time.monotonic() - t_call0, 6)
                step_raw_events.append(
                    {
                        "app_name": str(_app_name),
                        "api_name": str(_api_name),
                        "tool_id": full_api,
                        "arguments": req_copy,
                        "result": None,
                        "success": False,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "execution_time": elapsed,
                    }
                )
                raise

        world.requester.request = hooked_request

        for step_id in range(int(max_steps)):
            # --- 3.2 Pre-retrieval state ---
            pre_history = retriever.get_history_snapshot()
            pre_state_features = (
                retriever.get_state_features_snapshot()
                if hasattr(retriever, "get_state_features_snapshot")
                else {}
            )
            previously_retrieved_tools = sorted(seen_docs_in_dialog)
            previously_called_tools = list(dict.fromkeys(called_tools_history))
            visible_tools_before = sorted(seen_docs_in_dialog)
            remaining_steps = int(max_steps) - step_id

            # --- 3.3 Retrieval & Selection ---
            ret = retriever.retrieve_step(
                top_k=top_k,
                pool_k=pool_k,
                strategy=strategy_name,
                temperature=sampling_temp,
                rng=rng,
            )
            selected_tool_ids: list[str] = list(ret["selected_tool_ids"])
            selected_set = set(selected_tool_ids)

            for tid in selected_tool_ids:
                if tid not in first_retrieved_step_map:
                    first_retrieved_step_map[tid] = step_id
                last_retrieved_step_map[tid] = step_id

            docs_text = retriever.format_docs(selected_tool_ids)
            user_msg = _build_step_user_message(
                prompt_profile=eff_prompt_profile,
                step_id=step_id,
                max_steps=int(max_steps),
                instruction=instruction,
                selected_tool_ids=selected_tool_ids,
                docs_text=docs_text,
            )
            messages.append({"role": "user", "content": user_msg})
            seen_docs_in_dialog.update(selected_tool_ids)

            # 增量消息记录（保证 reconstruct_step_messages 100% 字节级无损还原）
            delta_messages = [dict(m) for m in messages[last_sent_msg_count:]]
            total_message_count = len(messages)
            last_sent_msg_count = len(messages)
            messages_record = {
                "mode": "incremental_append",
                "delta_messages": delta_messages,
                "total_message_count": total_message_count,
            }

            # --- 3.4 LLM Generation ---
            t_llm0 = time.monotonic()
            try:
                llm_res = llm.generate(messages)
            except Exception as exc:
                llm_elapsed = round(time.monotonic() - t_llm0, 4)
                total_llm_latency += llm_elapsed
                is_overflow = _is_context_overflow_error(exc)
                if is_overflow:
                    context_overflow = True
                    termination_reason = "context_overflow"
                else:
                    llm_error = True
                    termination_reason = "llm_error"

                err_str = f"{type(exc).__name__}: {exc}"
                step_record: dict[str, Any] = {
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "task_id": task_id,
                    "step_id": step_id,
                    # 3.2
                    "history": pre_history,
                    "previous_action": prev_action,
                    "previous_observation": prev_observation,
                    "previous_error": prev_error,
                    "previously_retrieved_tools": previously_retrieved_tools,
                    "previously_called_tools": previously_called_tools,
                    "visible_tools": visible_tools_before,
                    "remaining_steps": remaining_steps,
                    "state_features": pre_state_features,
                    # 3.3
                    **ret,
                    # 3.4
                    "messages": messages_record,
                    "tool_documents": {
                        "catalog_version": catalog_version,
                        "tool_ids": list(selected_tool_ids),
                    },
                    "prompt_tool_order": list(selected_tool_ids),
                    "llm_response": None,
                    "reasoning_content": None,
                    "generated_code": "",
                    "executed_code": "",
                    "finish_reason": "context_overflow" if is_overflow else "error",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": None,
                    "latency": llm_elapsed,
                    "retry_count": 0,
                    "is_truncated": is_overflow,
                    "truncation_info": {
                        "output_truncated": False,
                        "observation_truncated": False,
                        "context_overflow": is_overflow,
                    },
                    # 3.5
                    "execution_result": "",
                    "stdout": "",
                    "traceback": err_str,
                    "observation": "",
                    "execution_success": False,
                    "state_changes": None,
                    "num_api_calls": 0,
                    "num_biz_calls": 0,
                    "block_tool_coverage": None,
                    "block_first_api_hit": None,
                    "had_miss": False,
                    "task_completed": False,
                }
                steps.append(step_record)
                break

            raw_text = llm_res.get("raw_text")
            if raw_text is None:
                raw_text = llm_res.get("text", "")
            clean_text = llm_res.get("clean_text")
            if clean_text is None:
                clean_text = llm_res.get("text", raw_text)
            reasoning_content = llm_res.get("reasoning_content")
            finish_reason = llm_res.get("finish_reason")
            in_tok = int(llm_res.get("prompt_tokens", 0) or 0)
            out_tok = int(llm_res.get("completion_tokens", 0) or 0)
            reas_tok = llm_res.get("reasoning_tokens")
            latency = float(llm_res.get("seconds", time.monotonic() - t_llm0) or 0.0)
            retry_count = int(llm_res.get("retry_count", 0) or 0)
            is_truncated = bool(llm_res.get("is_truncated", finish_reason == "length"))

            total_input_tokens += in_tok
            total_output_tokens += out_tok
            if reas_tok is not None:
                has_reasoning_tokens = True
                total_reasoning_tokens += int(reas_tok)
            total_llm_latency += latency

            code = extract_python_code(clean_text or "")
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})

            # --- 3.5 Sandbox execution & API call capture ---
            step_raw_events.clear()
            exec_output = str(world.execute(code))
            tb_str = _extract_traceback(exec_output)
            exec_success = tb_str is None

            obs_text, obs_truncated = _truncate_text(exec_output, 1500)
            task_done = bool(world.task_completed())

            step_api_calls: list[dict[str, Any]] = []
            for call_idx, raw_ev in enumerate(step_raw_events):
                tool_id = raw_ev["tool_id"]
                rec = retriever.record_event(
                    tool_id,
                    raw_ev["arguments"],
                    raw_ev["result"],
                    success=raw_ev["success"],
                    error_type=raw_ev["error_type"],
                )
                is_sup = raw_ev["app_name"] == "supervisor"
                if not is_sup:
                    called_tools_history.append(tool_id)

                call_record = {
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "task_id": task_id,
                    "step_id": step_id,
                    "call_id": f"{episode_id}_s{step_id}_c{call_idx}",
                    "call_index": call_idx,
                    "tool_id": tool_id,
                    "app_name": raw_ev["app_name"],
                    "api_name": raw_ev["api_name"],
                    "is_supervisor": is_sup,
                    "arguments": safe_json_value(raw_ev["arguments"]),
                    "result": safe_json_value(raw_ev["result"]),
                    "success": bool(raw_ev["success"]),
                    "error_type": raw_ev["error_type"],
                    "error_message": raw_ev["error_message"],
                    "execution_time": float(raw_ev["execution_time"]),
                    "retrieved_current_step": bool(tool_id in selected_set),
                    "first_retrieved_step": first_retrieved_step_map.get(tool_id),
                    "last_retrieved_step": last_retrieved_step_map.get(tool_id),
                    "visible_at_call": bool(tool_id in seen_docs_in_dialog),
                    "return_features": rec["return_features"] if rec else None,
                }
                step_api_calls.append(call_record)
                api_calls.append(call_record)

            biz_called = [c["tool_id"] for c in step_api_calls if not c["is_supervisor"]]
            uniq_biz_called = list(dict.fromkeys(biz_called))
            cov = (
                sum(1 for a in uniq_biz_called if a in selected_set) / len(uniq_biz_called)
                if uniq_biz_called
                else None
            )
            first_hit = (biz_called[0] in selected_set) if biz_called else None
            miss_apis = [a for a in uniq_biz_called if a not in seen_docs_in_dialog]

            step_record = {
                "run_id": run_id,
                "episode_id": episode_id,
                "task_id": task_id,
                "step_id": step_id,
                # 3.2
                "history": pre_history,
                "previous_action": prev_action,
                "previous_observation": prev_observation,
                "previous_error": prev_error,
                "previously_retrieved_tools": previously_retrieved_tools,
                "previously_called_tools": previously_called_tools,
                "visible_tools": visible_tools_before,
                "remaining_steps": remaining_steps,
                "state_features": pre_state_features,
                # 3.3
                **ret,
                # 3.4
                "messages": messages_record,
                "tool_documents": {
                    "catalog_version": catalog_version,
                    "tool_ids": list(selected_tool_ids),
                },
                "prompt_tool_order": list(selected_tool_ids),
                "llm_response": raw_text,
                "reasoning_content": reasoning_content,
                "generated_code": code,
                "executed_code": code,
                "finish_reason": finish_reason,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "reasoning_tokens": int(reas_tok) if reas_tok is not None else None,
                "latency": round(latency, 6),
                "retry_count": retry_count,
                "is_truncated": is_truncated,
                "truncation_info": {
                    "output_truncated": is_truncated,
                    "observation_truncated": obs_truncated,
                    "context_overflow": False,
                },
                # 3.5
                "execution_result": exec_output,
                "stdout": exec_output,
                "traceback": tb_str,
                "observation": obs_text,
                "execution_success": exec_success,
                "state_changes": {
                    "task_completed": task_done,
                    "num_api_calls": len(step_api_calls),
                    "num_biz_calls": len(biz_called),
                },
                "num_api_calls": len(step_api_calls),
                "num_biz_calls": len(biz_called),
                "block_tool_coverage": cov,
                "block_first_api_hit": first_hit,
                "had_miss": len(miss_apis) > 0,
                "task_completed": task_done,
            }
            steps.append(step_record)

            prev_action = {
                "generated_code": code,
                "executed_code": code,
                "called_tools": [c["tool_id"] for c in step_api_calls],
            }
            prev_observation = obs_text
            prev_error = tb_str

            if task_done:
                task_completed_flag = True
                termination_reason = "task_completed"
                break

            messages.append(
                {
                    "role": "user",
                    "content": _build_execution_feedback(
                        prompt_profile=eff_prompt_profile,
                        step_id=step_id,
                        obs_text=obs_text,
                        tb_str=tb_str,
                    ),
                }
            )

        # --- 3.6 Final evaluation ---
        eval_res = world.evaluate()
        eval_dict = (
            eval_res.to_dict()
            if hasattr(eval_res, "to_dict")
            else (dict(eval_res) if isinstance(eval_res, dict) else {})
        )
        task_success = bool(getattr(eval_res, "success", eval_dict.get("success", False)))
        passed_tests = int(getattr(eval_res, "pass_count", eval_dict.get("pass_count", 0)))
        total_tests = int(getattr(eval_res, "total_count", eval_dict.get("total_count", 1)))
        unit_test_results = _extract_unit_test_results(eval_res, eval_dict)

    total_latency = round(time.monotonic() - t_ep0, 4)
    terminated = bool(task_completed_flag)
    truncated = not terminated

    # 聚合步骤与调用指标
    n_steps = len(steps)
    n_exec_ok = sum(1 for s in steps if s.get("execution_success"))
    n_trunc_out = sum(1 for s in steps if s.get("is_truncated"))
    n_api_calls = len(api_calls)
    n_biz_calls = sum(1 for c in api_calls if not c.get("is_supervisor"))
    n_tool_errs = sum(1 for c in api_calls if not c.get("success"))

    cov_vals = [
        float(s["block_tool_coverage"])
        for s in steps
        if s.get("block_tool_coverage") is not None
    ]
    first_vals = [
        1.0 if s["block_first_api_hit"] else 0.0
        for s in steps
        if s.get("block_first_api_hit") is not None
    ]

    # 计算探索槽位实际使用率
    last_called_step: dict[str, int] = {}
    for c in api_calls:
        if not c.get("is_supervisor"):
            tid = c["tool_id"]
            sid = int(c["step_id"])
            if sid >= last_called_step.get(tid, -1):
                last_called_step[tid] = sid

    explored_used_cnt = 0
    explored_total_cnt = 0
    for s in steps:
        sid = int(s["step_id"])
        anchors = set(s.get("anchor_tool_ids") or [])
        for tid in s.get("selected_tool_ids") or []:
            if tid not in anchors:
                explored_total_cnt += 1
                if last_called_step.get(tid, -1) >= sid:
                    explored_used_cnt += 1

    scenario_id = task_id.split("_")[0]

    # 3.1 Episode record
    episode_record: dict[str, Any] = {
        "run_id": run_id,
        "episode_id": episode_id,
        "task_id": task_id,
        "split": split,
        "instruction": instruction,
        "scenario_id": scenario_id,
        "seed": int(seed),
        "strategy_name": strategy_name,
        "llm_model": llm_model,
        "thinking_mode": thinking_mode,
        "generation_config": safe_json_value(generation_cfg),
        "retriever_checkpoint": retriever_checkpoint,
        "retriever_config": safe_json_value(retriever_config or {}),
        "environment_version": environment_version,
        "code_version": code_version,
        "max_steps": int(max_steps),
        "prompt_profile": eff_prompt_profile,
        "catalog_version": catalog_version,
    }

    # 3.6 Evaluation record (episode_reward filled after recompute_causal_rewards)
    evaluation_record: dict[str, Any] = {
        "run_id": run_id,
        "episode_id": episode_id,
        "task_id": task_id,
        "scenario_id": scenario_id,
        "split": split,
        "strategy_name": strategy_name,
        "seed": int(seed),
        "task_success": task_success,
        "terminal_success": task_success,
        "unit_test_results": unit_test_results,
        "passed_tests": passed_tests,
        "total_tests": total_tests,
        "unit_pass_rate": float(passed_tests / max(1, total_tests)),
        "termination_reason": termination_reason,
        "terminated": terminated,
        "truncated": truncated,
        "total_steps": n_steps,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "reasoning_tokens": total_reasoning_tokens if has_reasoning_tokens else None,
        "total_tokens": total_input_tokens + total_output_tokens,
        "total_latency": total_latency,
        "total_llm_latency": round(total_llm_latency, 4),
        "num_code_executions": n_steps,
        "num_code_execution_successes": n_exec_ok,
        "code_exec_total_count": n_steps,
        "code_exec_success_count": n_exec_ok,
        "code_execution_success_rate": float(n_exec_ok / n_steps) if n_steps > 0 else None,
        "num_api_calls": n_api_calls,
        "num_biz_calls": n_biz_calls,
        "num_tool_call_errors": n_tool_errs,
        "tool_call_total_count": n_api_calls,
        "tool_call_error_count": n_tool_errs,
        "tool_call_error_rate": float(n_tool_errs / n_api_calls) if n_api_calls > 0 else None,
        "context_overflow": context_overflow,
        "num_truncated_outputs": n_trunc_out,
        "output_truncated_steps": n_trunc_out,
        "output_truncation_rate": float(n_trunc_out / n_steps) if n_steps > 0 else None,
        "mean_block_tool_coverage": float(sum(cov_vals) / len(cov_vals)) if cov_vals else None,
        "mean_block_first_api_hit": float(sum(first_vals) / len(first_vals)) if first_vals else None,
        "explored_used_cnt": explored_used_cnt,
        "explored_total_cnt": explored_total_cnt,
        "explored_used_rate": (
            float(explored_used_cnt / explored_total_cnt) if explored_total_cnt > 0 else None
        ),
        "episode_reward": 0.0,
        "reward_config": eff_reward_config,
    }

    reward_records, episode_reward = recompute_causal_rewards(
        steps,
        api_calls,
        evaluation_record,
        reward_config=eff_reward_config,
    )
    evaluation_record["episode_reward"] = float(episode_reward)
    episode_record["episode_reward"] = float(episode_reward)
    episode_record["task_success"] = task_success

    return {
        "episode": episode_record,
        "steps": steps,
        "api_calls": api_calls,
        "rewards": reward_records,
        "evaluation": evaluation_record,
    }


# ---------------------------------------------------------------------------
# Task set & collection plan resolution
# ---------------------------------------------------------------------------

def _select_diverse_subset(task_ids: list[str], count: int) -> list[str]:
    """从任务列表中优先按不同 scenario_id 确定性挑选代表性子集。"""
    chosen: list[str] = []
    seen_scenarios: set[str] = set()
    for tid in task_ids:
        sc = tid.split("_")[0]
        if sc not in seen_scenarios:
            chosen.append(tid)
            seen_scenarios.add(sc)
            if len(chosen) >= count:
                return chosen
    for tid in task_ids:
        if tid not in chosen:
            chosen.append(tid)
            if len(chosen) >= count:
                break
    return chosen


def resolve_task_list(
    *,
    task_set: str,
    task_ids_arg: str | None,
    split_path: Path,
) -> tuple[list[str], str]:
    """根据 --task-set 或 --task-ids 返回 (task_ids, split_name)。"""
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids: list[str] = list(split_data["train_task_ids"])
    dev_ids: list[str] = list(split_data["dev_task_ids"])

    if task_ids_arg:
        explicit = [x.strip() for x in task_ids_arg.split(",") if x.strip()]
        if not explicit:
            raise ValueError("--task-ids must not be empty")
        train_set = set(train_ids)
        dev_set = set(dev_ids)
        if all(t in train_set for t in explicit):
            return explicit, "train"
        if all(t in dev_set for t in explicit):
            return explicit, "dev"
        return explicit, "custom"

    if task_set == "train90":
        return train_ids, "train"
    if task_set == "dev57":
        return dev_ids, "dev"
    if task_set == "pilot15":
        return _select_diverse_subset(dev_ids, 15), "dev"
    if task_set == "smoke5":
        return _select_diverse_subset(dev_ids, 5), "dev"
    raise ValueError(f"Unsupported task_set={task_set!r}")


def build_collection_jobs(
    *,
    task_ids: list[str],
    split: str,
    collection_plan: str,
    strategy: str,
    seeds: list[int],
    run_id: str,
) -> list[dict[str, Any]]:
    """展开采集计划为逐 Episode 任务列表。"""
    if collection_plan == "train270":
        plan_specs: list[tuple[str, int]] = [
            ("greedy", 42),
            ("guided_sampling", 101),
            ("guided_sampling", 202),
        ]
    elif collection_plan == "single":
        plan_specs = [(strategy, s) for s in seeds]
    else:
        raise ValueError(f"Unsupported collection_plan={collection_plan!r}")

    jobs: list[dict[str, Any]] = []
    for strat, seed in plan_specs:
        for tid in task_ids:
            ep_id = f"{run_id}__{tid}__{strat}__s{seed}"
            jobs.append(
                {
                    "task_id": tid,
                    "split": split,
                    "strategy_name": strat,
                    "seed": int(seed),
                    "episode_id": ep_id,
                    "experiment_name": ep_id,
                }
            )
    return jobs


# ---------------------------------------------------------------------------
# Multiprocessing worker helpers (module top-level for `spawn` safety)
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, Any] = {}


def _build_llm_client(cfg: dict[str, Any], *, worker_idx: int = 0) -> GeminiCodeClient:
    return GeminiCodeClient(
        model=cfg.get("model"),
        provider=cfg["provider"],
        base_url=cfg.get("base_url"),
        api_key=cfg.get("api_key"),
        temperature=cfg.get("temperature"),
        top_p=cfg.get("top_p"),
        max_tokens=int(cfg["max_tokens"]),
        thinking_mode=cfg.get("thinking_mode"),
        thinking_param_style=cfg.get("thinking_param_style", "auto"),
        timeout_seconds=cfg.get("timeout_seconds"),
        key_offset=worker_idx,
        allowed_key_indices=cfg.get("key_indices"),
    )


def _build_retriever_adapter(cfg: dict[str, Any]) -> TrajectoryRetrieverAdapter:
    return TrajectoryRetrieverAdapter(
        retriever_mode=cfg["retriever_mode"],
        head_type=cfg["head_type"],
        checkpoint_path=cfg.get("checkpoint"),
        init_phase2_ckpt=cfg.get("init_phase2_ckpt"),
        init_unified_ckpt=cfg.get("init_unified_ckpt"),
        cache_path=cfg["cache_path"],
        data_store=cfg["data_store"],
        appworld_data=cfg["appworld_data"],
        device=cfg["device"],
        anchor_k=int(cfg["anchor_k"]),
        pool_k=int(cfg["pool_k"]),
        seen_penalty=float(cfg["seen_penalty"]),
        prior_temp=float(cfg["prior_temp"]),
        policy_version=cfg["policy_version"],
        omit_full_logits=bool(cfg["omit_full_logits"]),
        hybrid_zs_k=int(cfg.get("hybrid_zs_k", 16)),
        hybrid_zs_source=str(cfg.get("hybrid_zs_source", "card_raw_mix")),
        hybrid_zs_app_cap=int(cfg.get("hybrid_zs_app_cap", 8)),
        hybrid_zs_skip_seen=bool(cfg.get("hybrid_zs_skip_seen", True)),
        top8_zs_reserve_k=int(cfg.get("top8_zs_reserve_k", 0)),
        anchor_type=str(cfg.get("anchor_type", "blend")),
        dep_npz_path=cfg.get("dep_npz_path"),
        dep_schema_path=cfg.get("dep_schema_path"),
    )


def _init_worker(cfg: dict[str, Any]) -> None:
    if cfg.get("appworld_root"):
        os.environ["APPWORLD_ROOT"] = str(cfg["appworld_root"])

    proc = mp.current_process()
    worker_idx = (proc._identity[0] - 1) if getattr(proc, "_identity", None) else 0

    _WORKER_CTX["cfg"] = cfg
    _WORKER_CTX["retriever"] = _build_retriever_adapter(cfg)
    _WORKER_CTX["llm"] = _build_llm_client(cfg, worker_idx=worker_idx)


def _worker_run_episode(job: dict[str, Any]) -> dict[str, Any]:
    try:
        cfg = _WORKER_CTX["cfg"]
        retriever = _WORKER_CTX["retriever"]
        llm = _WORKER_CTX["llm"]

        bundle = run_episode_and_collect(
            run_id=cfg["run_id"],
            episode_id=job["episode_id"],
            task_id=job["task_id"],
            split=job["split"],
            strategy_name=job["strategy_name"],
            seed=int(job["seed"]),
            retriever=retriever,
            llm=llm,
            experiment_name=job["experiment_name"],
            max_steps=int(cfg["max_steps"]),
            top_k=int(cfg["top_k"]),
            pool_k=int(cfg["pool_k"]),
            sampling_temp=float(cfg["sampling_temp"]),
            catalog_version=cfg["catalog_version"],
            retriever_checkpoint=cfg.get("effective_checkpoint"),
            retriever_config=retriever.retriever_config(),
            environment_version=cfg.get("environment_version"),
            code_version=cfg.get("code_version"),
            reward_config=DEFAULT_REWARD_CONFIG,
            prompt_profile=cfg.get("prompt_profile", "default"),
            appworld_root=cfg.get("appworld_root"),
        )
        return {"ok": True, "job": job, "bundle": bundle}
    except Exception:
        return {
            "ok": False,
            "job": job,
            "error": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AppWorld v2 unified evaluation and multi-strategy trajectory collector."
    )
    # Task selection
    p.add_argument(
        "--task-set",
        choices=["smoke5", "pilot15", "dev57", "train90"],
        default="smoke5",
        help="Predefined task split/subset.",
    )
    p.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Comma-separated explicit task IDs overriding --task-set.",
    )
    p.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT))

    # Retriever configuration
    p.add_argument(
        "--retriever-mode",
        choices=list(SUPPORTED_RETRIEVER_MODES),
        default="unified_e2e",
    )
    p.add_argument("--head-type", choices=["guided", "res_mlp"], default="guided")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--init-phase2-ckpt", type=str, default=None)
    p.add_argument("--init-unified-ckpt", type=str, default=None)
    p.add_argument("--anchor-k", type=int, default=4)
    p.add_argument("--pool-k", type=int, default=32)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seen-penalty", type=float, default=5.0)
    p.add_argument("--prior-temp", type=float, default=1.0)
    p.add_argument("--policy-version", type=str, default="eval")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--hybrid-zs-k", type=int, default=16)
    p.add_argument("--hybrid-zs-source", choices=["card", "raw", "blend", "card_raw_mix"], default="card_raw_mix")
    p.add_argument("--hybrid-zs-app-cap", type=int, default=8)
    p.add_argument("--hybrid-zs-skip-seen", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--top8-zs-reserve-k",
        type=int,
        default=0,
        help="For decoupled_dep: reserve k slots in Top-8 directly from Hybrid Pool Channel B (0 keeps original behavior).",
    )
    p.add_argument("--anchor-type", choices=["raw", "card", "blend"], default="blend")
    p.add_argument("--dep-npz-path", type=str, default=None)
    p.add_argument("--dep-schema-path", type=str, default=None)

    # Collection plan & sampling
    p.add_argument("--collection-plan", choices=["single", "train270"], default="single")
    p.add_argument("--strategy", choices=["greedy", "guided_sampling"], default="greedy")
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument("--sampling-temp", type=float, default=1.0)

    # LLM configuration
    p.add_argument("--provider", choices=["vllm", "sonnet", "gemini"], default="vllm")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument(
        "--thinking-mode",
        choices=["default", "off", "low", "high", "xhigh"],
        default="default",
    )
    p.add_argument(
        "--thinking-param-style",
        choices=["auto", "reasoning_effort", "qwen_chat_template", "none"],
        default="auto",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument(
        "--prompt-profile",
        choices=list(SUPPORTED_PROMPT_PROFILES),
        default="default",
        help="Agent interaction prompt profile (default preserves original prompts).",
    )
    p.add_argument("--timeout-seconds", type=float, default=None)
    p.add_argument("--key-indices", type=str, default=None)

    # Runtime & output
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--output-root", type=str, default="trajectories")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--omit-full-logits", action="store_true", default=False)
    p.add_argument("--export-review-md", action="store_true", default=False)

    # Data paths
    p.add_argument("--cache-path", type=str, default=str(DEFAULT_CACHE))
    p.add_argument("--data-store", type=str, default=str(DEFAULT_STORE))
    p.add_argument("--appworld-root", type=str, default=str(DEFAULT_APPWORLD_ROOT))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.appworld_root:
        os.environ["APPWORLD_ROOT"] = str(args.appworld_root)

    run_id = args.run_id or f"run_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    seeds = _parse_int_list(args.seeds)
    key_indices = _parse_key_indices(args.key_indices)
    appworld_data = Path(args.appworld_root) / "data"

    # 解析任务列表与采集计划
    task_ids, split_name = resolve_task_list(
        task_set=args.task_set,
        task_ids_arg=args.task_ids,
        split_path=Path(args.split_path),
    )
    all_jobs = build_collection_jobs(
        task_ids=task_ids,
        split=split_name,
        collection_plan=args.collection_plan,
        strategy=args.strategy,
        seeds=seeds,
        run_id=run_id,
    )

    # 确定模型名称（若未显式传入，从 provider 默认配置解析）
    effective_model = args.model
    if not effective_model:
        try:
            _, _, default_model = load_provider_key_pool(args.provider)
            effective_model = default_model
        except Exception:
            effective_model = args.provider
    model_slug = _slugify_model_name(effective_model)

    effective_ckpt = (
        args.init_unified_ckpt
        or args.init_phase2_ckpt
        or args.checkpoint
        or (
            str(DEFAULT_PHASE2_CKPT)
            if args.retriever_mode == "phase2_guided"
            else (str(DEFAULT_PHASE1_CKPT) if args.retriever_mode in ("unified_e2e", "phase1_gru") else None)
        )
    )

    # 收集 manifest 与 tool_catalog
    manifest = collect_manifest(
        ROOT,
        llm_model=effective_model,
        thinking_mode=args.thinking_mode,
        retriever_checkpoint=effective_ckpt,
        appworld_root=args.appworld_root,
        extra={
            "provider": args.provider,
            "retriever_mode": args.retriever_mode,
            "head_type": args.head_type,
            "task_set": args.task_set,
            "split": split_name,
            "collection_plan": args.collection_plan,
            "prompt_profile": args.prompt_profile,
        },
    )

    # 构建主进程检索器以生成 tool_catalog（单进程模式下也直接复用）
    worker_cfg: dict[str, Any] = {
        "run_id": run_id,
        "retriever_mode": args.retriever_mode,
        "head_type": args.head_type,
        "checkpoint": args.checkpoint,
        "init_phase2_ckpt": args.init_phase2_ckpt,
        "init_unified_ckpt": args.init_unified_ckpt,
        "effective_checkpoint": effective_ckpt,
        "cache_path": args.cache_path,
        "data_store": args.data_store,
        "appworld_root": args.appworld_root,
        "appworld_data": str(appworld_data),
        "device": args.device,
        "anchor_k": args.anchor_k,
        "pool_k": args.pool_k,
        "top_k": args.top_k,
        "seen_penalty": args.seen_penalty,
        "prior_temp": args.prior_temp,
        "policy_version": args.policy_version,
        "omit_full_logits": args.omit_full_logits,
        "hybrid_zs_k": args.hybrid_zs_k,
        "hybrid_zs_source": args.hybrid_zs_source,
        "hybrid_zs_app_cap": args.hybrid_zs_app_cap,
        "hybrid_zs_skip_seen": args.hybrid_zs_skip_seen,
        "top8_zs_reserve_k": args.top8_zs_reserve_k,
        "anchor_type": args.anchor_type,
        "dep_npz_path": args.dep_npz_path,
        "dep_schema_path": args.dep_schema_path,
        "sampling_temp": args.sampling_temp,
        "provider": args.provider,
        "model": effective_model,
        "base_url": args.base_url,
        "api_key": args.api_key,
        "thinking_mode": args.thinking_mode,
        "thinking_param_style": args.thinking_param_style,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "prompt_profile": args.prompt_profile,
        "timeout_seconds": args.timeout_seconds,
        "key_indices": key_indices,
        "environment_version": manifest.get("environment_version"),
        "code_version": manifest.get("code_version"),
    }

    main_retriever = _build_retriever_adapter(worker_cfg)
    raw_catalog_path = Path(args.data_store) / "1_canonical" / "catalog.jsonl"
    raw_catalog: list[dict[str, Any]] | None = None
    if raw_catalog_path.exists():
        raw_catalog = [
            json.loads(line)
            for line in raw_catalog_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    tool_catalog = build_tool_catalog_payload(
        main_retriever.api_ids,
        main_retriever.compact_docs,
        raw_catalog=raw_catalog,
    )
    catalog_version = str(tool_catalog.get("catalog_version", "unknown"))
    worker_cfg["catalog_version"] = catalog_version

    # 初始化 9 文件写入器（自动脱敏 config.json 并原子写 manifest/tool_catalog）
    run_config = vars(args).copy()
    run_config["run_id"] = run_id
    run_config["effective_model"] = effective_model
    run_config["model_slug"] = model_slug
    run_config["split"] = split_name
    run_config["num_tasks"] = len(task_ids)
    run_config["num_planned_episodes"] = len(all_jobs)
    run_config["effective_checkpoint"] = effective_ckpt
    run_config["catalog_version"] = catalog_version

    writer = TrajectoryRunWriter(
        output_root=Path(args.output_root),
        model_slug=model_slug,
        run_id=run_id,
        config=run_config,
        manifest=manifest,
        tool_catalog=tool_catalog,
    )

    pending_jobs = all_jobs
    if args.resume:
        removed = writer.reconcile_incomplete_episodes()
        completed = writer.load_completed_keys()
        pending_jobs = [
            j
            for j in all_jobs
            if (j["task_id"], j["strategy_name"], int(j["seed"])) not in completed
        ]
        print(
            f"[Collect] Resume enabled: cleaned {removed} orphan rows, "
            f"{len(completed)} completed, {len(pending_jobs)}/{len(all_jobs)} pending.",
            flush=True,
        )
    else:
        print(
            f"[Collect] Starting run_id={run_id} model={effective_model} "
            f"mode={args.retriever_mode} plan={args.collection_plan} "
            f"episodes={len(pending_jobs)} workers={args.workers}",
            flush=True,
        )

    def _log_progress(done_idx: int, total_cnt: int, bundle: dict[str, Any]) -> None:
        ev = bundle["evaluation"]
        print(
            f"  [{done_idx}/{total_cnt}] {ev['task_id']} ({ev['strategy_name']}, s={ev['seed']}) -> "
            f"{'PASS' if ev['task_success'] else 'FAIL'} "
            f"(unit={ev['passed_tests']}/{ev['total_tests']}, "
            f"steps={ev['total_steps']}, reward={ev['episode_reward']:.3f}, "
            f"reason={ev['termination_reason']})",
            flush=True,
        )

    if pending_jobs:
        if int(args.workers) <= 1:
            llm = _build_llm_client(worker_cfg, worker_idx=0)
            for idx, job in enumerate(pending_jobs, start=1):
                try:
                    bundle = run_episode_and_collect(
                        run_id=run_id,
                        episode_id=job["episode_id"],
                        task_id=job["task_id"],
                        split=job["split"],
                        strategy_name=job["strategy_name"],
                        seed=int(job["seed"]),
                        retriever=main_retriever,
                        llm=llm,
                        experiment_name=job["experiment_name"],
                        max_steps=int(args.max_steps),
                        top_k=int(args.top_k),
                        pool_k=int(args.pool_k),
                        sampling_temp=float(args.sampling_temp),
                        catalog_version=catalog_version,
                        retriever_checkpoint=effective_ckpt,
                        retriever_config=main_retriever.retriever_config(),
                        environment_version=manifest.get("environment_version"),
                        code_version=manifest.get("code_version"),
                        reward_config=DEFAULT_REWARD_CONFIG,
                        prompt_profile=args.prompt_profile,
                        appworld_root=args.appworld_root,
                    )
                    writer.append_episode(bundle)
                    _log_progress(idx, len(pending_jobs), bundle)
                except Exception:
                    print(f"  [ERROR] {job['episode_id']}:", flush=True)
                    traceback.print_exc()
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(worker_cfg,),
            ) as executor:
                future_map = {
                    executor.submit(_worker_run_episode, job): job for job in pending_jobs
                }
                done_cnt = 0
                for fut in as_completed(future_map):
                    done_cnt += 1
                    job = future_map[fut]
                    res = fut.result()
                    if not res.get("ok"):
                        print(
                            f"  [ERROR {done_cnt}/{len(pending_jobs)}] {job['episode_id']}:\n"
                            f"{res.get('error')}",
                            flush=True,
                        )
                        continue
                    bundle = res["bundle"]
                    writer.append_episode(bundle)
                    _log_progress(done_cnt, len(pending_jobs), bundle)

    if args.export_review_md:
        out_md = writer.run_dir / "review_episodes.md"
        export_readable_episodes(writer.run_dir, out_md, num_success=1, num_fail=1)
        print(f"[Collect] Exported readable review report to {out_md}", flush=True)

    print(f"[Collect] Finished. Output directory: {writer.run_dir}", flush=True)


if __name__ == "__main__":
    main()
