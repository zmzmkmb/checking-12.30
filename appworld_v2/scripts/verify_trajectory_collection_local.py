#!/usr/bin/env python3
"""离线单测：全面审计 Qwen4/vLLM LLM 适配器、Plackett-Luce 采样、9 文件轨迹落盘、
增量消息重建、因果奖励重算、断点续跑幂等与 UnifiedGuidedE2ERetriever 真实模型集成。

用法：
  # 仅核心无外部依赖测试（纯 Python 3.9+ 标准库即可运行）
  python3 appworld_v2/scripts/verify_trajectory_collection_local.py

  # 包含真实 PyTorch UnifiedGuidedE2ERetriever 集成测试
  python3 appworld_v2/scripts/verify_trajectory_collection_local.py --require-torch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

_env_root = os.environ.get("PROJECT_ROOT")
ROOT = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from appworld_v2.llm_client import (  # noqa: E402
    GeminiCodeClient,
    extract_python_code,
    strip_thinking_tags,
)
from appworld_v2.scripts.collect_trajectories import (  # noqa: E402
    TrajectoryRetrieverAdapter,
    run_episode_and_collect,
)
from appworld_v2.trajectory_logger import (  # noqa: E402
    DEFAULT_REWARD_CONFIG,
    TrajectoryRunWriter,
    build_tool_catalog_payload,
    collect_manifest,
    export_readable_episodes,
    recompute_causal_rewards,
    reconstruct_step_messages,
    sample_plackett_luce_step,
)


# ---------------------------------------------------------------------------
# 1. Thinking tag stripping & Python code extraction
# ---------------------------------------------------------------------------

def audit_thinking_and_code_extraction() -> None:
    print("\n=== [Audit 1] strip_thinking_tags & extract_python_code ===")

    # 1a. Distractor code block inside <think>...</think> followed by real code block
    raw_with_distractor = (
        "<think>\nLet me draft an approach:\n"
        "```python\nprint('WRONG_DISTRACTOR')\n```\n"
        "Actually I should call the right API.\n</think>\n"
        "Here is the code:\n```python\nres = apis.mail.list_messages()\nprint(res)\n```"
    )
    clean, thinking = strip_thinking_tags(raw_with_distractor)
    assert thinking is not None and "WRONG_DISTRACTOR" in thinking, f"Bad thinking: {thinking!r}"
    assert "WRONG_DISTRACTOR" not in clean, f"Distractor leaked into clean: {clean!r}"
    extracted = extract_python_code(raw_with_distractor)
    assert extracted == "res = apis.mail.list_messages()\nprint(res)", f"Got: {extracted!r}"

    # 1b. Case-insensitive & multiple <THINK> blocks
    raw_multi = "<THINK>step 1</THINK>mid<think>\nstep 2\n</think>\n```py\nx = 42\nprint(x)\n```"
    clean_m, think_m = strip_thinking_tags(raw_multi)
    assert think_m == "step 1\n\nstep 2", f"Unexpected multi thinking: {think_m!r}"
    assert extract_python_code(raw_multi) == "x = 42\nprint(x)"

    # 1c. Unclosed <think> (truncated during reasoning)
    raw_unclosed_think = "prefix\n<think>still reasoning...\n```python\nshould_not_extract()\n```"
    clean_u, think_u = strip_thinking_tags(raw_unclosed_think)
    assert clean_u == "prefix", f"Expected 'prefix', got {clean_u!r}"
    assert think_u is not None and "should_not_extract" in think_u
    assert extract_python_code(raw_unclosed_think) == "prefix"

    # 1d. Unclosed ```python fence (truncated during code generation)
    raw_unclosed_fence = "<think>done</think>\n```python\na = 1\nb = 2\nprint(a + b)"
    assert extract_python_code(raw_unclosed_fence) == "a = 1\nb = 2\nprint(a + b)"

    # 1e. Plain code without fences
    raw_plain = "  print(apis.supervisor.show_profile())  "
    assert extract_python_code(raw_plain) == "print(apis.supervisor.show_profile())"

    print("  -> PASS (distractor think, multi-think, unclosed think, unclosed fence, plain code)")


# ---------------------------------------------------------------------------
# 2. GeminiCodeClient request kwargs & Mock response parsing
# ---------------------------------------------------------------------------

class _MockOpenAIClient:
    """Zero-dependency stand-in for openai.OpenAI."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        pass


class _TestableGeminiCodeClient(GeminiCodeClient):
    """Subclass overriding _make_client so tests run without openai/httpx installed."""

    def __init__(self, mock_clients: list[_MockOpenAIClient], *args: Any, **kwargs: Any) -> None:
        self._injected_clients = list(mock_clients)
        self._inject_cursor = 0
        super().__init__(*args, **kwargs)

    def _make_client(self, api_key: str) -> Any:
        client = self._injected_clients[self._inject_cursor % len(self._injected_clients)]
        self._inject_cursor += 1
        return client


def _make_fake_completion(
    *,
    content: str,
    finish_reason: str = "stop",
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    reasoning_tokens: int | None = None,
    reasoning_content: str | None = None,
) -> Any:
    msg = types.SimpleNamespace(content=content)
    if reasoning_content is not None:
        msg.reasoning_content = reasoning_content
    usage = types.SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    if reasoning_tokens is not None:
        usage.completion_tokens_details = types.SimpleNamespace(
            reasoning_tokens=reasoning_tokens
        )
    choice = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice], usage=usage)


def audit_llm_client_requests_and_parsing() -> None:
    print("\n=== [Audit 2] GeminiCodeClient kwargs & mock response parsing ===")
    sample_msgs = [{"role": "user", "content": "hi"}]

    # Ensure VLLM_THINKING_PARAM_STYLE does not interfere with explicit style tests
    old_env = os.environ.pop("VLLM_THINKING_PARAM_STYLE", None)
    try:
        # 2a. vllm + auto style across off/low/high/xhigh
        for mode in ("off", "low", "high", "xhigh"):
            c = _TestableGeminiCodeClient(
                [_MockOpenAIClient([])],
                model="Qwen/Qwen4-35B-A3B",
                provider="vllm",
                api_key="sk-secret-test-key",
                base_url="http://127.0.0.1:18000/v1",
                temperature=0.0,
                top_p=0.9,
                max_tokens=2048,
                thinking_mode=mode,
                thinking_param_style="auto",
            )
            kw = c._build_request_kwargs(sample_msgs)
            assert kw["model"] == "Qwen/Qwen4-35B-A3B"
            assert kw["temperature"] == 0.0
            assert kw["top_p"] == 0.9
            assert kw["max_tokens"] == 2048
            if mode == "off":
                assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
                assert "reasoning_effort" not in kw
            else:
                assert kw["reasoning_effort"] == mode
                assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}

            gcfg = c.generation_config()
            assert "api_key" not in gcfg and "sk-secret-test-key" not in json.dumps(gcfg)

        # 2b. qwen_chat_template style + user extra_body override merge
        c_qct_off = _TestableGeminiCodeClient(
            [_MockOpenAIClient([])],
            model="Qwen/Qwen4-35B-A3B",
            provider="vllm",
            api_key="EMPTY",
            thinking_mode="off",
            thinking_param_style="qwen_chat_template",
            extra_body={"top_k": 20},
        )
        kw_off = c_qct_off._build_request_kwargs(sample_msgs)
        assert kw_off["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
        assert kw_off["extra_body"]["top_k"] == 20

        c_qct_high = _TestableGeminiCodeClient(
            [_MockOpenAIClient([])],
            model="Qwen/Qwen4-35B-A3B",
            provider="vllm",
            api_key="EMPTY",
            thinking_mode="high",
            thinking_param_style="qwen_chat_template",
            extra_body={"chat_template_kwargs": {"custom_flag": True}},
        )
        kw_high = c_qct_high._build_request_kwargs(sample_msgs)
        assert kw_high["extra_body"]["chat_template_kwargs"] == {
            "enable_thinking": True,
            "reasoning_effort": "high",
            "custom_flag": True,
        }

        # 2c. reasoning_effort style
        c_re_off = _TestableGeminiCodeClient(
            [_MockOpenAIClient([])],
            model="Qwen/Qwen4-35B-A3B",
            provider="vllm",
            api_key="EMPTY",
            thinking_mode="off",
            thinking_param_style="reasoning_effort",
        )
        assert c_re_off._build_request_kwargs(sample_msgs)["reasoning_effort"] == "none"

        c_re_xhigh = _TestableGeminiCodeClient(
            [_MockOpenAIClient([])],
            model="Qwen/Qwen4-35B-A3B",
            provider="vllm",
            api_key="EMPTY",
            thinking_mode="xhigh",
            thinking_param_style="reasoning_effort",
        )
        assert c_re_xhigh._build_request_kwargs(sample_msgs)["reasoning_effort"] == "xhigh"

        # 2d. none style
        c_none = _TestableGeminiCodeClient(
            [_MockOpenAIClient([])],
            model="Qwen/Qwen4-35B-A3B",
            provider="vllm",
            api_key="EMPTY",
            thinking_mode="high",
            thinking_param_style="none",
        )
        kw_none = c_none._build_request_kwargs(sample_msgs)
        assert "reasoning_effort" not in kw_none and "extra_body" not in kw_none

        # 2e. Mock response parsing: retry + reasoning_content + reasoning_tokens + finish_reason/is_truncated
        import appworld_v2.llm_client as llm_mod

        orig_sleep = llm_mod.time.sleep
        llm_mod.time.sleep = lambda _s: None
        try:
            mock_c = _MockOpenAIClient(
                [
                    RuntimeError("transient 429 rate limit"),
                    _make_fake_completion(
                        content="<think>plan</think>\n```python\nprint(1)\n```",
                        finish_reason="stop",
                        prompt_tokens=200,
                        completion_tokens=60,
                        reasoning_tokens=25,
                        reasoning_content="api-level reasoning",
                    ),
                    _make_fake_completion(
                        content="<think>long thought",
                        finish_reason="length",
                        prompt_tokens=300,
                        completion_tokens=4096,
                        reasoning_tokens=4000,
                        reasoning_content=None,
                    ),
                ]
            )
            client = _TestableGeminiCodeClient(
                [mock_c],
                model="Qwen/Qwen4-35B-A3B",
                provider="vllm",
                api_key="EMPTY",
                thinking_mode="low",
            )
            res1 = client.generate(sample_msgs)
            assert res1["finish_reason"] == "stop"
            assert res1["reasoning_tokens"] == 25
            assert res1["reasoning_content"] == "api-level reasoning"
            assert res1["retry_count"] == 1
            assert res1["is_truncated"] is False
            assert res1["clean_text"] == "```python\nprint(1)\n```"
            assert res1["prompt_tokens"] == 200 and res1["completion_tokens"] == 60

            res2 = client.generate(sample_msgs)
            assert res2["finish_reason"] == "length"
            assert res2["reasoning_tokens"] == 4000
            assert res2["reasoning_content"] == "long thought"
            assert res2["retry_count"] == 0
            assert res2["is_truncated"] is True
        finally:
            llm_mod.time.sleep = orig_sleep
    finally:
        if old_env is not None:
            os.environ["VLLM_THINKING_PARAM_STYLE"] = old_env

    print("  -> PASS (vllm thinking modes/styles, extra_body merge, retry & response parsing)")


# ---------------------------------------------------------------------------
# 3. Plackett-Luce without-replacement sampling & greedy determinism
# ---------------------------------------------------------------------------

def audit_plackett_luce_sampling() -> None:
    print("\n=== [Audit 3] sample_plackett_luce_step ===")
    logits = [1.2, -0.5, 2.3, 0.0, 0.7, -1.8, 1.9, 0.3]
    k = 4

    # 3a. Stochastic sampling across multiple temperatures & seeds
    for temp in (0.7, 1.0, 1.5):
        rng = random.Random(101)
        out = sample_plackett_luce_step(logits, k, temperature=temp, stochastic=True, rng=rng)
        chosen = out["chosen_local_indices"]
        masks = out["action_masks"]
        probs = out["selection_probs"]
        log_probs = out["action_log_probs"]
        joint_lp = out["joint_action_log_prob"]
        sel_types = out["selection_types"]

        assert len(chosen) == k and len(set(chosen)) == k, f"Duplicates or wrong len: {chosen}"
        assert len(masks) == k and all(len(m) == len(logits) for m in masks)
        assert sel_types == ["stochastic"] * k

        # Independent recomputation of masks, conditional probs, and joint log-prob
        avail = [True] * len(logits)
        expected_joint_lp = 0.0
        for slot in range(k):
            expected_mask = [1 if a else 0 for a in avail]
            assert masks[slot] == expected_mask, f"Mask mismatch at slot {slot}"
            idx = chosen[slot]
            assert avail[idx], f"Index {idx} was already sampled!"

            scaled = [logits[i] / temp for i in range(len(logits)) if avail[i]]
            m_s = max(scaled)
            denom = sum(math.exp(s - m_s) for s in scaled)
            log_z = m_s + math.log(denom)
            exp_lp = (logits[idx] / temp) - log_z
            exp_p = math.exp(exp_lp)

            assert abs(probs[slot] - exp_p) < 1e-6, f"Prob err: {probs[slot]} vs {exp_p}"
            assert abs(log_probs[slot] - exp_lp) < 1e-6, f"LogProb err: {log_probs[slot]} vs {exp_lp}"
            expected_joint_lp += exp_lp
            avail[idx] = False

        assert abs(joint_lp - expected_joint_lp) < 1e-6, (
            f"Joint log_prob err: {joint_lp} vs {expected_joint_lp}"
        )

    # 3b. Greedy mode
    g_out = sample_plackett_luce_step(logits, k, temperature=1.0, stochastic=False)
    assert g_out["chosen_local_indices"] == [2, 6, 0, 4], f"Unexpected greedy order: {g_out['chosen_local_indices']}"
    assert g_out["joint_action_log_prob"] == 0.0
    assert g_out["action_log_probs"] == [0.0] * k
    assert g_out["selection_probs"] == [1.0] * k
    assert g_out["selection_types"] == ["deterministic"] * k

    print("  -> PASS (without-replacement masks, conditional & joint log-prob < 1e-6, greedy == 0.0)")


# ---------------------------------------------------------------------------
# 4. End-to-end Mock sandbox loop (9 files, TODO 3.1-3.6, resume, export)
# ---------------------------------------------------------------------------

class _FakeRequester:
    def __init__(self, world: "_FakeAppWorld") -> None:
        self._world = world

    def request(self, app_name: str, api_name: str, **kwargs: Any) -> Any:
        full = f"{app_name}.{api_name}"
        if full == "supervisor.complete_task":
            self._world._completed = True
            return {"status": "completed", "answer": kwargs.get("answer")}
        if full == "mail.fail_api":
            raise ValueError("simulated API error")
        return {"ok": True, "api": full, "echo": kwargs}


class _FakeAppWorld:
    def __init__(
        self,
        *,
        task_id: str,
        experiment_name: str,
        instruction: str,
        succeed_eval: bool,
        pass_count: int,
        total_count: int,
    ) -> None:
        self.task = types.SimpleNamespace(instruction=instruction, task_id=task_id)
        self.experiment_name = experiment_name
        self.requester = _FakeRequester(self)
        self._completed = False
        self._succeed_eval = succeed_eval
        self._pass_count = pass_count
        self._total_count = total_count

    def __enter__(self) -> "_FakeAppWorld":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def execute(self, code: str) -> str:
        # Execute controlled mock commands against self.requester.request
        if "CALL_STEP_0_SUCCESS" in code:
            r1 = self.requester.request("supervisor", "show_profile")
            r2 = self.requester.request("mail", "list_messages", folder="inbox")
            return f"profile={r1}\nmessages={r2}"
        if "CALL_STEP_1_COMPLETE" in code:
            r1 = self.requester.request("mail", "send_message", to="alice@example.com")
            r2 = self.requester.request("supervisor", "complete_task", answer="done")
            return f"sent={r1}\ncompleted={r2}"
        if "CALL_FAIL_AND_MISS" in code:
            try:
                self.requester.request("mail", "fail_api", x=1)
            except ValueError as exc:
                # Also call an unretrieved API to trigger miss_penalty
                self.requester.request("calendar", "hidden_unretrieved_api", day="today")
                return f"Traceback (most recent call last):\nValueError: {exc}"
        return "noop"

    def task_completed(self) -> bool:
        return self._completed

    def evaluate(self) -> Any:
        passes = [{"name": f"test_{i}", "passed": True} for i in range(self._pass_count)]
        failures = [
            {"name": f"test_{i}", "passed": False}
            for i in range(self._pass_count, self._total_count)
        ]
        payload = {
            "success": self._succeed_eval,
            "pass_count": self._pass_count,
            "total_count": self._total_count,
            "passes": passes,
            "failures": failures,
        }
        return types.SimpleNamespace(
            success=self._succeed_eval,
            pass_count=self._pass_count,
            total_count=self._total_count,
            to_dict=lambda: payload,
        )


class _FakeLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.model = "Qwen/Qwen4-35B-A3B"
        self.thinking_mode = "low"
        self._responses = list(responses)
        self.captured_messages: list[list[dict[str, str]]] = []

    def generation_config(self) -> dict[str, Any]:
        return {
            "provider": "vllm",
            "model": self.model,
            "temperature": 0.0,
            "top_p": 0.95,
            "max_tokens": 4096,
            "thinking_mode": self.thinking_mode,
        }

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.captured_messages.append([dict(m) for m in messages])
        return dict(self._responses.pop(0))


class _FakeRetriever:
    def __init__(self) -> None:
        self.api_ids = [
            "mail.list_messages",
            "mail.send_message",
            "mail.fail_api",
            "mail.delete_message",
            "contacts.search",
            "contacts.get",
            "notes.create",
            "notes.list",
            "notes.update",
            "notes.delete",
            "calendar.list_events",
            "calendar.create_event",
            "calendar.hidden_unretrieved_api",
        ]
        self.compact_docs = {tid: f"{tid}(...): Mock doc for {tid}" for tid in self.api_ids}
        self._history: list[dict[str, Any]] = []
        self._task_id: str | None = None
        self._step = 0

    def retriever_config(self) -> dict[str, Any]:
        return {"retriever_mode": "mock_retriever", "anchor_k": 4, "pool_k": 10}

    def reset(self, task_id: str) -> None:
        self._task_id = task_id
        self._history = []
        self._step = 0

    def record_event(
        self,
        api_id: str,
        input_kwargs: Any,
        response: Any,
        *,
        success: bool = True,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        rec = {
            "api_id": api_id,
            "success": success,
            "error_type": error_type,
            "return_features": {"ok": 1 if success else 0},
        }
        self._history.append(rec)
        return rec

    def get_history_snapshot(self) -> list[dict[str, Any]]:
        return [dict(h) for h in self._history]

    def get_state_features_snapshot(self) -> dict[str, Any]:
        return {"step": self._step, "history_len": len(self._history)}

    def format_docs(self, api_ids: list[str]) -> str:
        return "\n".join(self.compact_docs.get(a, a) for a in api_ids)

    def retrieve_step(
        self,
        top_k: int = 8,
        pool_k: int = 10,
        strategy: str = "greedy",
        temperature: float = 1.0,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        self._step += 1
        # Keep calendar.hidden_unretrieved_api out of candidate pool so miss_penalty is testable
        pool_apis = self.api_ids[:10]
        anchor_apis = pool_apis[:4]
        rem_apis = pool_apis[4:]
        base_after = [2.0 - 0.25 * i for i in range(len(rem_apis))]
        rerank = [0.1 * ((-1) ** i) for i in range(len(rem_apis))]
        adjusted = [b + r for b, r in zip(base_after, rerank)]
        pl = sample_plackett_luce_step(
            adjusted,
            min(top_k - len(anchor_apis), len(rem_apis)),
            temperature=temperature,
            stochastic=(strategy == "guided_sampling"),
            rng=rng,
        )
        explore_selected = [rem_apis[i] for i in pl["chosen_local_indices"]]
        selected = anchor_apis + explore_selected
        return {
            "candidate_tool_ids": pool_apis,
            "retrieval_logits": [round(3.0 - 0.1 * i, 6) for i in range(len(self.api_ids))],
            "candidate_scores": [round(3.0 - 0.1 * i, 6) for i in range(len(pool_apis))],
            "anchor_tool_ids": anchor_apis,
            "explore_candidate_tool_ids": rem_apis,
            "online_features": [[0.1 * j for j in range(6)] for _ in rem_apis],
            "rerank_logits": rerank,
            "adjusted_logits": adjusted,
            "base_logits_after_penalty": base_after,
            "action_mask": pl["action_masks"],
            "selected_tool_ids": selected,
            "selection_order": list(selected),
            "selection_type": ["deterministic"] * len(anchor_apis) + list(pl["selection_types"]),
            "selection_probs": [1.0] * len(anchor_apis) + list(pl["selection_probs"]),
            "action_log_probs": [0.0] * len(anchor_apis) + list(pl["action_log_probs"]),
            "joint_action_log_prob": float(pl["joint_action_log_prob"]),
            "policy_version": "mock_v1",
            "temperature": float(temperature),
        }


def _manual_causal_rewards(
    steps: list[dict[str, Any]],
    api_calls: list[dict[str, Any]],
    evaluation: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[float], float]:
    """Independent reference implementation of the causal slot reward formula."""
    r_term = (1.0 if evaluation["task_success"] else 0.0) + cfg["w_unit_pass"] * (
        evaluation["passed_tests"] / max(1, evaluation["total_tests"])
    )
    sorted_steps = sorted(steps, key=lambda s: int(s["step_id"]))
    n = len(sorted_steps)
    last_ok: dict[str, int] = {}
    last_err: dict[str, int] = {}
    had_miss: list[bool] = [False] * n
    for pos, st in enumerate(sorted_steps):
        sid = int(st["step_id"])
        for c in api_calls:
            if int(c["step_id"]) != sid or c.get("is_supervisor") or c.get("app_name") == "supervisor":
                continue
            tid = str(c["tool_id"])
            if c["success"]:
                last_ok[tid] = pos
            else:
                last_err[tid] = pos
            if c.get("visible_at_call") is False:
                had_miss[pos] = True

    step_rewards: list[float] = []
    for pos, st in enumerate(sorted_steps):
        disc = cfg["gamma"] ** (n - 1 - pos)
        mp = cfg["miss_penalty"] if had_miss[pos] else 0.0
        trs: list[float] = []
        for tid in st["selected_tool_ids"]:
            used_ok = 1.0 if last_ok.get(tid, -1) >= pos else 0.0
            used_err = 1.0 if (used_ok == 0.0 and last_err.get(tid, -1) >= pos) else 0.0
            if used_ok > 0 or used_err > 0:
                r = cfg["w_used_ok"] * used_ok + cfg["w_used_err"] * used_err + mp + disc * cfg["w_term_used"] * r_term
            else:
                r = mp + disc * cfg["w_term_unused"] * r_term
            trs.append(r)
        step_rewards.append(sum(trs) / len(trs))
    return step_rewards, sum(step_rewards)


def audit_mock_e2e_pipeline() -> None:
    print("\n=== [Audit 4] End-to-End Mock Sandbox, 9 Files, Fields 3.1-3.6, Resume & Export ===")

    with tempfile.TemporaryDirectory(prefix="traj_verify_") as tmpdir:
        tmp_root = Path(tmpdir)
        retriever = _FakeRetriever()
        tool_catalog = build_tool_catalog_payload(retriever.api_ids, retriever.compact_docs)
        manifest = collect_manifest(
            ROOT,
            llm_model="Qwen/Qwen4-35B-A3B",
            thinking_mode="low",
            retriever_checkpoint="mock_ckpt.pt",
        )
        raw_config = {
            "run_id": "run_mock_001",
            "api_key": "sk-TOP-SECRET-KEY-999",
            "nested_auth": {
                "server_password": "super-secret-password",
                "access_token": "ghp_secret_token_abc",
            },
            "max_tokens": 4096,
            "input_tokens": 512,
            "output_tokens": 128,
            "reasoning_tokens": 32,
            "total_tokens": 640,
        }

        writer = TrajectoryRunWriter(
            output_root=tmp_root / "trajectories",
            model_slug="qwen4_35b",
            run_id="run_mock_001",
            config=raw_config,
            manifest=manifest,
            tool_catalog=tool_catalog,
        )

        # Episode 1: SUCCESS (greedy, 2 steps)
        llm_ok = _FakeLLM(
            [
                {
                    "text": "```python\nCALL_STEP_0_SUCCESS\n```",
                    "raw_text": "<think>check inbox</think>\n```python\nCALL_STEP_0_SUCCESS\n```",
                    "clean_text": "```python\nCALL_STEP_0_SUCCESS\n```",
                    "reasoning_content": "check inbox",
                    "finish_reason": "stop",
                    "prompt_tokens": 500,
                    "completion_tokens": 80,
                    "reasoning_tokens": 20,
                    "seconds": 0.42,
                    "retry_count": 0,
                    "is_truncated": False,
                },
                {
                    "text": "```python\nCALL_STEP_1_COMPLETE\n```",
                    "raw_text": "<think>send & finish</think>\n```python\nCALL_STEP_1_COMPLETE\n```",
                    "clean_text": "```python\nCALL_STEP_1_COMPLETE\n```",
                    "reasoning_content": "send & finish",
                    "finish_reason": "stop",
                    "prompt_tokens": 700,
                    "completion_tokens": 90,
                    "reasoning_tokens": 25,
                    "seconds": 0.51,
                    "retry_count": 0,
                    "is_truncated": False,
                },
            ]
        )
        bundle_ok = run_episode_and_collect(
            run_id="run_mock_001",
            episode_id="ep_ok_001",
            task_id="scenA_1",
            split="dev",
            strategy_name="greedy",
            seed=42,
            retriever=retriever,
            llm=llm_ok,
            experiment_name="ep_ok_001",
            max_steps=4,
            top_k=8,
            pool_k=10,
            sampling_temp=1.0,
            catalog_version=tool_catalog["catalog_version"],
            retriever_checkpoint="mock_ckpt.pt",
            environment_version=manifest["environment_version"],
            code_version=manifest["code_version"],
            world_factory=lambda task_id, experiment_name: _FakeAppWorld(
                task_id=task_id,
                experiment_name=experiment_name,
                instruction="Send confirmation email to Alice.",
                succeed_eval=True,
                pass_count=3,
                total_count=3,
            ),
        )
        writer.append_episode(bundle_ok)

        # Episode 2: FAIL (guided_sampling, 2 steps hitting max_steps=2 with error & miss)
        llm_fail = _FakeLLM(
            [
                {
                    "text": "```python\nCALL_FAIL_AND_MISS\n```",
                    "raw_text": "<think>try fail</think>\n```python\nCALL_FAIL_AND_MISS\n```",
                    "clean_text": "```python\nCALL_FAIL_AND_MISS\n```",
                    "reasoning_content": "try fail",
                    "finish_reason": "length",
                    "prompt_tokens": 520,
                    "completion_tokens": 110,
                    "reasoning_tokens": 30,
                    "seconds": 0.60,
                    "retry_count": 1,
                    "is_truncated": True,
                },
                {
                    "text": "```python\nCALL_STEP_0_SUCCESS\n```",
                    "raw_text": "```python\nCALL_STEP_0_SUCCESS\n```",
                    "clean_text": "```python\nCALL_STEP_0_SUCCESS\n```",
                    "reasoning_content": None,
                    "finish_reason": "stop",
                    "prompt_tokens": 680,
                    "completion_tokens": 70,
                    "reasoning_tokens": 0,
                    "seconds": 0.35,
                    "retry_count": 0,
                    "is_truncated": False,
                },
            ]
        )
        bundle_fail = run_episode_and_collect(
            run_id="run_mock_001",
            episode_id="ep_fail_001",
            task_id="scenB_1",
            split="dev",
            strategy_name="guided_sampling",
            seed=101,
            retriever=retriever,
            llm=llm_fail,
            experiment_name="ep_fail_001",
            max_steps=2,
            top_k=8,
            pool_k=10,
            sampling_temp=0.9,
            catalog_version=tool_catalog["catalog_version"],
            retriever_checkpoint="mock_ckpt.pt",
            environment_version=manifest["environment_version"],
            code_version=manifest["code_version"],
            world_factory=lambda task_id, experiment_name: _FakeAppWorld(
                task_id=task_id,
                experiment_name=experiment_name,
                instruction="Schedule a meeting on calendar.",
                succeed_eval=False,
                pass_count=1,
                total_count=4,
            ),
        )
        writer.append_episode(bundle_fail)

        # 4a. Check all 9 files exist
        expected_files = [
            "config.json",
            "manifest.json",
            "tool_catalog.json",
            "episodes.jsonl",
            "steps.jsonl",
            "api_calls.jsonl",
            "rewards.jsonl",
            "evaluation.jsonl",
            "summary.json",
        ]
        for fname in expected_files:
            fpath = writer.run_dir / fname
            assert fpath.is_file(), f"Missing required file: {fpath}"

        # 4b. Check config.json secret redaction & token count preservation
        cfg_text = (writer.run_dir / "config.json").read_text(encoding="utf-8")
        for secret in ("sk-TOP-SECRET-KEY-999", "super-secret-password", "ghp_secret_token_abc"):
            assert secret not in cfg_text, f"Secret leaked into config.json: {secret}"
        cfg_loaded = json.loads(cfg_text)
        assert cfg_loaded["api_key"] == "***REDACTED***"
        assert cfg_loaded["nested_auth"]["server_password"] == "***REDACTED***"
        assert cfg_loaded["nested_auth"]["access_token"] == "***REDACTED***"
        assert cfg_loaded["max_tokens"] == 4096
        assert cfg_loaded["input_tokens"] == 512
        assert cfg_loaded["output_tokens"] == 128
        assert cfg_loaded["reasoning_tokens"] == 32
        assert cfg_loaded["total_tokens"] == 640

        # 4c. Check TODO 3.1 - 3.6 fields completeness
        req_3_1 = {
            "run_id", "episode_id", "task_id", "split", "instruction", "scenario_id",
            "seed", "llm_model", "thinking_mode", "generation_config",
            "retriever_checkpoint", "retriever_config", "environment_version",
            "code_version", "max_steps",
        }
        req_3_2 = {
            "step_id", "history", "previous_action", "previous_observation",
            "previous_error", "previously_retrieved_tools", "previously_called_tools",
            "visible_tools", "remaining_steps", "state_features",
        }
        req_3_3 = {
            "candidate_tool_ids", "retrieval_logits", "candidate_scores",
            "online_features", "rerank_logits", "adjusted_logits",
            "base_logits_after_penalty", "action_mask", "selected_tool_ids",
            "selection_order", "selection_type", "selection_probs",
            "action_log_probs", "joint_action_log_prob", "policy_version", "temperature",
        }
        req_3_4 = {
            "messages", "tool_documents", "prompt_tool_order", "llm_response",
            "generated_code", "executed_code", "finish_reason", "input_tokens",
            "output_tokens", "reasoning_tokens", "latency", "retry_count", "truncation_info",
        }
        req_3_5_step = {
            "execution_result", "stdout", "traceback", "observation",
            "execution_success", "state_changes",
        }
        req_3_5_call = {
            "call_id", "call_index", "tool_id", "app_name", "api_name", "arguments",
            "result", "success", "error_type", "error_message", "execution_time",
            "retrieved_current_step", "first_retrieved_step", "last_retrieved_step",
            "visible_at_call",
        }
        req_3_6_rew = {
            "step_reward", "tool_rewards", "reward_components", "reward_config", "episode_reward",
        }
        req_3_6_eval = {
            "episode_reward", "task_success", "unit_test_results", "passed_tests",
            "total_tests", "termination_reason", "terminated", "truncated",
            "total_steps", "total_tokens", "total_latency",
        }

        for bundle, fake_llm in ((bundle_ok, llm_ok), (bundle_fail, llm_fail)):
            assert req_3_1.issubset(bundle["episode"].keys()), f"Missing 3.1: {req_3_1 - set(bundle['episode'])}"
            assert req_3_6_eval.issubset(bundle["evaluation"].keys()), f"Missing 3.6 eval: {req_3_6_eval - set(bundle['evaluation'])}"
            for st in bundle["steps"]:
                for label, req_set in (
                    ("3.2", req_3_2), ("3.3", req_3_3), ("3.4", req_3_4), ("3.5_step", req_3_5_step)
                ):
                    missing = req_set - set(st.keys())
                    assert not missing, f"Missing {label} keys: {missing}"
            for call in bundle["api_calls"]:
                missing = req_3_5_call - set(call.keys())
                assert not missing, f"Missing 3.5 call keys: {missing}"
            for rew in bundle["rewards"]:
                missing = req_3_6_rew - set(rew.keys())
                assert not missing, f"Missing 3.6 reward keys: {missing}"

            # 4d. 100% byte-identical reconstruct_step_messages
            for idx, expected_msgs in enumerate(fake_llm.captured_messages):
                reconstructed = reconstruct_step_messages(bundle["steps"], idx)
                assert json.dumps(reconstructed, ensure_ascii=False) == json.dumps(
                    expected_msgs, ensure_ascii=False
                ), f"Message reconstruction mismatch at step {idx}"

            # 4e. recompute_causal_rewards matches recorded & independent formula (< 1e-6),
            #     and custom reward weights take effect accurately
            re_records, re_ep_rew = recompute_causal_rewards(
                bundle["steps"], bundle["api_calls"], bundle["evaluation"]
            )
            assert abs(re_ep_rew - bundle["evaluation"]["episode_reward"]) < 1e-6
            man_steps, man_ep = _manual_causal_rewards(
                bundle["steps"], bundle["api_calls"], bundle["evaluation"], DEFAULT_REWARD_CONFIG
            )
            assert abs(re_ep_rew - man_ep) < 1e-6, f"Manual ep reward mismatch: {re_ep_rew} vs {man_ep}"
            for r_rec, m_val in zip(re_records, man_steps):
                assert abs(r_rec["step_reward"] - m_val) < 1e-6

            custom_cfg = dict(DEFAULT_REWARD_CONFIG)
            custom_cfg.update({"w_used_ok": 2.5, "w_unit_pass": 1.2, "miss_penalty": -0.9})
            re_custom, re_custom_ep = recompute_causal_rewards(
                bundle["steps"], bundle["api_calls"], bundle["evaluation"], reward_config=custom_cfg
            )
            man_c_steps, man_c_ep = _manual_causal_rewards(
                bundle["steps"], bundle["api_calls"], bundle["evaluation"], custom_cfg
            )
            assert abs(re_custom_ep - man_c_ep) < 1e-6
            assert abs(re_custom_ep - re_ep_rew) > 1e-3, "Custom weights did not change reward!"
            for r_rec, m_val in zip(re_custom, man_c_steps):
                assert abs(r_rec["step_reward"] - m_val) < 1e-6

        # 4f. Verify Greedy joint_action_log_prob == 0.0 and Guided Sampling < 0.0
        assert all(st["joint_action_log_prob"] == 0.0 for st in bundle_ok["steps"])
        assert all(st["joint_action_log_prob"] < 0.0 for st in bundle_fail["steps"])

        # 4g. Verify --resume idempotency + orphan row cleanup
        with writer.episodes_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"episode_id": "ep_orphan_crash", "task_id": "crash_1"}) + "\n")
            fh.write("{corrupted_json_line\n")
        with writer.steps_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"episode_id": "ep_orphan_crash", "step_id": 0}) + "\n")
        with writer.api_calls_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"episode_id": "ep_orphan_crash", "call_id": "c0"}) + "\n")
        with writer.rewards_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"episode_id": "ep_orphan_crash", "step_id": 0}) + "\n")

        removed_first = writer.reconcile_incomplete_episodes()
        assert removed_first == 5, f"Expected 5 orphan/corrupt rows removed, got {removed_first}"
        removed_second = writer.reconcile_incomplete_episodes()
        assert removed_second == 0, f"Reconcile should be idempotent, got {removed_second}"

        completed_keys = writer.load_completed_keys()
        assert completed_keys == {("scenA_1", "greedy", 42), ("scenB_1", "guided_sampling", 101)}, (
            f"Unexpected completed keys: {completed_keys}"
        )

        # 4h. Verify summary.json & export_readable_episodes
        summary = json.loads(writer.summary_path.read_text(encoding="utf-8"))
        assert summary["num_episodes"] == 2
        assert abs(summary["TGC"] - 0.5) < 1e-6
        assert "greedy" in summary["by_strategy"] and "guided_sampling" in summary["by_strategy"]

        out_md = writer.run_dir / "review_episodes.md"
        exported = export_readable_episodes(writer.run_dir, out_md, num_success=1, num_fail=1)
        assert exported.is_file()
        md_text = exported.read_text(encoding="utf-8")
        assert "[SUCCESS]" in md_text and "[FAIL]" in md_text
        assert "scenA_1" in md_text and "scenB_1" in md_text

    print(
        "  -> PASS (9 files, TODO 3.1-3.6, byte-identical message replay, "
        "causal rewards < 1e-6, resume orphan cleanup, secret redaction, markdown export)"
    )


# ---------------------------------------------------------------------------
# 5. Full PyTorch real UnifiedGuidedE2ERetriever integration audit
# ---------------------------------------------------------------------------

def audit_torch_real_model_integration() -> None:
    print("\n=== [Audit 5] Real PyTorch UnifiedGuidedE2ERetriever Integration ===")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from appworld_v2.unified_e2e_model import UnifiedGuidedE2ERetriever

    torch.manual_seed(42)
    n_apis = 451
    emb_dim = 1024

    api_ids = [f"app{i % 10}.api_{i}" for i in range(n_apis)]
    all_api_vecs = F.normalize(torch.randn(n_apis, emb_dim), dim=-1)
    task_vecs_np = F.normalize(torch.randn(2, emb_dim), dim=-1).numpy()

    class _SyntheticBaseRetriever:
        def __init__(self) -> None:
            self.api_ids = api_ids
            self.api_id_to_idx = {a: i for i, a in enumerate(api_ids)}
            self.task_id_to_idx = {"task_0": 0, "task_1": 1}
            self.all_api_vecs = all_api_vecs
            self.api_vecs_np = all_api_vecs.numpy()
            self.task_vecs_np = task_vecs_np
            self.compact_docs = {a: f"{a}()" for a in api_ids}
            self.current_task_id: str | None = None
            self.history_events: list[dict[str, Any]] = []

        def reset(self, task_id: str) -> None:
            self.current_task_id = task_id
            self.history_events = []

        def record_event(
            self,
            api_id: str,
            input_kwargs: Any,
            response: Any,
            *,
            success: bool = True,
            error_type: str | None = None,
        ) -> dict[str, Any] | None:
            if api_id not in self.api_id_to_idx:
                return None
            ev = {
                "api_id": api_id,
                "success": success,
                "error_type": error_type,
                "return_features": {
                    "top_type": "dict",
                    "item_count": 1,
                    "is_empty": False,
                    "has_error": not success,
                    "top_keys": ["ok"],
                    "nested_keys": [],
                },
            }
            self.history_events.append(ev)
            return ev

        def get_history_snapshot(self) -> list[dict[str, Any]]:
            return list(self.history_events)

        def format_docs(self, ids: list[str]) -> str:
            return "\n".join(self.compact_docs[a] for a in ids)

    model = UnifiedGuidedE2ERetriever(
        anchor_k=4,
        pool_k=32,
        seen_penalty=5.0,
        prior_temp=1.0,
    )
    # Perturb guided_head residual weights slightly so rerank_logits are non-zero
    with torch.no_grad():
        for p in model.guided_head.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.eval()

    base = _SyntheticBaseRetriever()
    adapter = TrajectoryRetrieverAdapter(
        retriever_mode="unified_e2e",
        base_retriever=base,
        model=model,
        head_type="guided",
        anchor_k=4,
        pool_k=32,
        seen_penalty=5.0,
        prior_temp=1.0,
        policy_version="test_unified_v1",
        omit_full_logits=False,
    )

    adapter.reset("task_0")

    # Step 0: greedy
    res_greedy = adapter.retrieve_step(top_k=8, pool_k=32, strategy="greedy", temperature=1.0)
    assert res_greedy["retrieval_logits"] is not None
    assert len(res_greedy["retrieval_logits"]) == 451, f"Got {len(res_greedy['retrieval_logits'])}"
    feats_g = np.asarray(res_greedy["online_features"], dtype=np.float64)
    assert feats_g.shape == (28, 6), f"Expected (28, 6), got {feats_g.shape}"
    mask_g = np.asarray(res_greedy["action_mask"], dtype=np.int64)
    assert mask_g.shape == (4, 28), f"Expected (4, 28), got {mask_g.shape}"

    rerank_g = np.asarray(res_greedy["rerank_logits"], dtype=np.float64)
    base_g = np.asarray(res_greedy["base_logits_after_penalty"], dtype=np.float64)
    adj_g = np.asarray(res_greedy["adjusted_logits"], dtype=np.float64)
    diff_g = float(np.max(np.abs((rerank_g + base_g) - adj_g)))
    assert diff_g < 1e-5, f"Greedy rerank + base != adjusted: max_diff={diff_g}"
    assert res_greedy["joint_action_log_prob"] == 0.0
    assert len(res_greedy["selected_tool_ids"]) == 8

    # Record an API event so step 1 has non-empty history, seen_mask, and online features
    adapter.record_event(
        res_greedy["selected_tool_ids"][0],
        {"k": "v"},
        {"ok": True},
        success=False,
        error_type="MockError",
    )

    # Step 1: guided_sampling
    res_samp = adapter.retrieve_step(
        top_k=8, pool_k=32, strategy="guided_sampling", temperature=0.8, rng=random.Random(77)
    )
    assert res_samp["retrieval_logits"] is not None
    assert len(res_samp["retrieval_logits"]) == 451
    feats_s = np.asarray(res_samp["online_features"], dtype=np.float64)
    assert feats_s.shape == (28, 6), f"Expected (28, 6), got {feats_s.shape}"
    mask_s = np.asarray(res_samp["action_mask"], dtype=np.int64)
    assert mask_s.shape == (4, 28), f"Expected (4, 28), got {mask_s.shape}"

    rerank_s = np.asarray(res_samp["rerank_logits"], dtype=np.float64)
    base_s = np.asarray(res_samp["base_logits_after_penalty"], dtype=np.float64)
    adj_s = np.asarray(res_samp["adjusted_logits"], dtype=np.float64)
    diff_s = float(np.max(np.abs((rerank_s + base_s) - adj_s)))
    assert diff_s < 1e-5, f"Sampling rerank + base != adjusted: max_diff={diff_s}"
    assert res_samp["joint_action_log_prob"] < 0.0
    assert res_samp["selection_type"] == ["deterministic"] * 4 + ["stochastic"] * 4
    assert len(set(res_samp["selected_tool_ids"])) == 8

    # Also verify omit_full_logits=True
    adapter.omit_full_logits = True
    res_omit = adapter.retrieve_step(top_k=8, pool_k=32, strategy="greedy", temperature=1.0)
    assert res_omit["retrieval_logits"] is None

    print(
        f"  -> PASS (451 logits, online_features=(28,6), action_mask=(4,28), "
        f"max|rerank+base-adj|={max(diff_g, diff_s):.2e}, greedy & guided_sampling)"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline verification for AppWorld v2 trajectory collection.")
    p.add_argument(
        "--require-torch",
        action="store_true",
        default=False,
        help="Run and require the full PyTorch UnifiedGuidedE2ERetriever integration audit.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    audit_thinking_and_code_extraction()
    audit_llm_client_requests_and_parsing()
    audit_plackett_luce_sampling()
    audit_mock_e2e_pipeline()
    print("\nALL_TRAJECTORY_CORE_AUDITS_PASSED")

    if args.require_torch:
        audit_torch_real_model_integration()
        print("\nALL_TRAJECTORY_COLLECTION_LOCAL_AUDITS_PASSED")


if __name__ == "__main__":
    main()
