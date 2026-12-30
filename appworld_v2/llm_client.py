"""多 Provider (Gemini / Sonnet / vLLM OpenAI 兼容接口) 多 API Key 自动轮换固定代码 LLM 客户端。"""

from __future__ import annotations

import copy
import os
import re
import time
from pathlib import Path
from typing import Any

_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_UNCLOSED_RE = re.compile(r"```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)

_VALID_THINKING_MODES = frozenset({"default", "off", "low", "high", "xhigh"})
_VALID_THINKING_STYLES = frozenset({"auto", "reasoning_effort", "qwen_chat_template", "none"})


def _safe_load_dotenv(dotenv_path: Path | str = ".env") -> None:
    """安全加载 .env；缺少 python-dotenv 时静默跳过。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path, override=False)


def _import_openai_httpx() -> tuple[Any, Any]:
    """延迟导入 openai 与 httpx，便于无第三方依赖环境测试纯函数。"""
    try:
        import httpx
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "Creating an LLM client requires 'openai' and 'httpx'. "
            "Install them in your Python environment."
        ) from exc
    return OpenAI, httpx


def strip_thinking_tags(text: str) -> tuple[str, str | None]:
    """移除所有 <think>...</think>（忽略大小写、跨行）；若存在未闭合 <think>... 则将其后全部文本归入 thinking。"""
    if not text:
        return "", None

    parts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            parts.append(inner)
        return ""

    cleaned = _THINK_CLOSED_RE.sub(_collect, text)
    unclosed = _THINK_UNCLOSED_RE.search(cleaned)
    if unclosed:
        inner = unclosed.group(1).strip()
        if inner:
            parts.append(inner)
        cleaned = cleaned[: unclosed.start()]

    extracted_thinking = "\n\n".join(parts) if parts else None
    return cleaned.strip(), extracted_thinking


def extract_python_code(text: str) -> str:
    """先移除 thinking 标签，再提取首个非空 Python 代码块（支持未闭合围栏回退）。"""
    clean_text, _ = strip_thinking_tags(text or "")
    for match in _CODE_BLOCK_RE.finditer(clean_text):
        code = match.group(1).strip()
        if code:
            return code
    unclosed = _CODE_BLOCK_UNCLOSED_RE.search(clean_text)
    if unclosed:
        code = unclosed.group(1).strip()
        if code:
            return code
    return clean_text.strip()


def _supports_custom_temperature(model_name: str) -> bool:
    """Claude 5 系列（如 claude-sonnet-5-5）不支持非默认 temperature。"""
    low = model_name.lower()
    return not any(tag in low for tag in ("sonnet-5", "opus-5", "haiku-5"))


def _provider_defaults(prov: str) -> tuple[str, str, str]:
    if prov == "gemini":
        return "GEMINI", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.1-flash-lite"
    if prov == "sonnet":
        return "SONNET", "https://api.sailapi.top/v1", "claude-sonnet-5-5"
    raise ValueError(f"Unsupported provider: {prov}")


def load_provider_key_pool(
    provider: str = "gemini", dotenv_path: Path | str = ".env"
) -> tuple[list[str], str, str]:
    """安全加载 .env 中指定 provider 的 API Key 池、Base URL 与默认模型（绝不打印密钥）。"""
    _safe_load_dotenv(dotenv_path)
    prov = provider.lower().strip()
    keys: list[str] = []

    if prov == "vllm":
        base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:18000/v1").strip().strip("'\"")
        default_model = os.getenv("VLLM_MODEL", "Qwen2.5-Coder-32B-Instruct-AWQ").strip().strip("'\"")
        api_key = os.getenv("VLLM_API_KEY", "EMPTY").strip().strip("'\"") or "EMPTY"
        return [api_key], base_url, default_model

    prefix, default_base, default_model_fallback = _provider_defaults(prov)

    raw_multi = os.getenv(f"{prefix}_API_KEYS", "")
    for item in raw_multi.split(","):
        val = item.strip().strip("'\"")
        if val and val not in keys:
            keys.append(val)

    single = os.getenv(f"{prefix}_API_KEY", "").strip().strip("'\"")
    if single and single not in keys:
        keys.append(single)
    for idx in range(1, 21):
        k_val = os.getenv(f"{prefix}_API_KEY_{idx}", "").strip().strip("'\"")
        if k_val and k_val not in keys:
            keys.append(k_val)

    if not keys:
        raise RuntimeError(f"未在环境变量或 .env 中找到 {prefix}_API_KEY / {prefix}_API_KEY_1..20")

    base_url = os.getenv(f"{prefix}_BASE_URL", default_base).strip().strip("'\"")
    default_model = os.getenv(f"{prefix}_MODEL", default_model_fallback).strip().strip("'\"")
    return keys, base_url, default_model


def load_gemini_key_pool(dotenv_path: Path | str = ".env") -> tuple[list[str], str, str]:
    """向后兼容别名：加载 Gemini API Key 池。"""
    return load_provider_key_pool("gemini", dotenv_path)


def probe_healthy_key_indices(
    model: str,
    dotenv_path: Path | str = ".env",
    reasoning_effort: str | None = None,
    provider: str = "gemini",
) -> list[int]:
    """逐一探测 Key 池，返回当前可用的 Key 下标列表（绝不打印密钥）。"""
    OpenAI, httpx = _import_openai_httpx()
    keys, base_url, default_model = load_provider_key_pool(provider, dotenv_path)
    target_model = model or default_model
    req_kwargs: dict[str, Any] = {
        "model": target_model,
        "messages": [{"role": "user", "content": "OK"}],
        "max_tokens": 16,
    }
    if _supports_custom_temperature(target_model):
        req_kwargs["temperature"] = 0.0
    if (
        provider.lower().strip() == "gemini"
        and reasoning_effort is not None
        and any(tag in target_model.lower() for tag in ("3-flash", "3.5-flash", "4-hydrogen", "3.8-flash"))
    ):
        req_kwargs["reasoning_effort"] = reasoning_effort

    healthy: list[int] = []
    print(f"[KeyProbe] Probing {len(keys)} {provider} keys with model={target_model} ...", flush=True)
    for idx, k in enumerate(keys):
        c = OpenAI(
            api_key=k,
            base_url=base_url,
            timeout=httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0),
            max_retries=0,
        )
        t0 = time.monotonic()
        try:
            c.chat.completions.create(**req_kwargs)
            print(f"  key#{idx}: OK ({time.monotonic() - t0:.2f}s)", flush=True)
            healthy.append(idx)
        except Exception as exc:
            print(
                f"  key#{idx}: SKIP ({time.monotonic() - t0:.2f}s) {type(exc).__name__}: {str(exc)[:100]}",
                flush=True,
            )
    return healthy


def _extract_reasoning_tokens(usage: Any) -> int:
    if usage is None:
        return 0
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        if isinstance(details, dict):
            val = details.get("reasoning_tokens")
        else:
            val = getattr(details, "reasoning_tokens", None)
        if val is not None:
            return int(val)
    direct = getattr(usage, "reasoning_tokens", None)
    if direct is not None:
        return int(direct)
    extra = getattr(usage, "model_extra", None)
    if isinstance(extra, dict):
        val = extra.get("reasoning_tokens")
        if val is not None:
            return int(val)
    return 0


def _extract_message_reasoning(message: Any) -> str | None:
    if message is None:
        return None
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(message, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


class GeminiCodeClient:
    """支持多 Key 自动轮换、指数退避重试与 vLLM 多级思考模式的固定代码生成客户端。"""

    def __init__(
        self,
        model: str | None = None,
        *,
        provider: str = "gemini",
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        dotenv_path: Path | str = ".env",
        key_offset: int = 0,
        allowed_key_indices: list[int] | None = None,
        top_p: float | None = None,
        thinking_mode: str | None = None,
        thinking_param_style: str = "auto",
        extra_body: dict[str, Any] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        prov = provider.lower().strip()
        if api_key is not None:
            _safe_load_dotenv(dotenv_path)
            if prov == "vllm":
                _, resolved_base, default_model = load_provider_key_pool(prov, dotenv_path)
            else:
                prefix, default_base, default_model_fallback = _provider_defaults(prov)
                resolved_base = os.getenv(f"{prefix}_BASE_URL", default_base).strip().strip("'\"")
                default_model = os.getenv(f"{prefix}_MODEL", default_model_fallback).strip().strip("'\"")
            all_keys = [api_key]
        else:
            all_keys, resolved_base, default_model = load_provider_key_pool(prov, dotenv_path)

        if allowed_key_indices:
            keys = [all_keys[i] for i in allowed_key_indices if 0 <= i < len(all_keys)]
        else:
            keys = all_keys
        if not keys:
            raise RuntimeError(f"No valid {provider} API keys available after filtering.")

        norm_thinking: str | None = None
        if thinking_mode is not None:
            norm_thinking = thinking_mode.strip().lower() or None
            if norm_thinking is not None and norm_thinking not in _VALID_THINKING_MODES:
                raise ValueError(
                    f"Unsupported thinking_mode={thinking_mode!r}; expected one of {sorted(_VALID_THINKING_MODES)}"
                )

        norm_style = (thinking_param_style or "auto").strip().lower()
        if norm_style == "auto":
            env_style = os.getenv("VLLM_THINKING_PARAM_STYLE", "").strip().lower()
            if env_style:
                norm_style = env_style
        if norm_style not in _VALID_THINKING_STYLES:
            raise ValueError(
                f"Unsupported thinking_param_style={thinking_param_style!r}; "
                f"expected one of {sorted(_VALID_THINKING_STYLES)}"
            )

        self.provider = prov
        self.keys = keys
        self.base_url = base_url.strip() if base_url is not None else resolved_base
        self.model = model or default_model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.thinking_mode = norm_thinking
        self.thinking_param_style = norm_style
        self.extra_body = copy.deepcopy(extra_body) if extra_body is not None else None
        self.timeout_seconds = timeout_seconds
        self._key_idx = key_offset % len(keys)
        self._clients = [self._make_client(k) for k in self.keys]

    def _make_client(self, api_key: str) -> Any:
        OpenAI, httpx = _import_openai_httpx()
        read_timeout = (
            float(self.timeout_seconds)
            if self.timeout_seconds is not None
            else (180.0 if self.provider == "vllm" else 90.0)
        )
        return OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=20.0, read=read_timeout, write=20.0, pool=20.0),
            max_retries=0,
        )

    def _build_request_kwargs(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        req_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None and _supports_custom_temperature(self.model):
            req_kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            req_kwargs["top_p"] = self.top_p
        if (
            self.provider == "gemini"
            and self.reasoning_effort is not None
            and any(tag in self.model.lower() for tag in ("3-flash", "3.5-flash", "4-hydrogen", "3.8-flash"))
        ):
            req_kwargs["reasoning_effort"] = self.reasoning_effort

        merged_extra: dict[str, Any] = {}
        if (
            self.provider == "vllm"
            and self.thinking_mode is not None
            and self.thinking_mode != "default"
        ):
            mode = self.thinking_mode
            style = self.thinking_param_style
            if style == "auto":
                if mode == "off":
                    merged_extra["chat_template_kwargs"] = {"enable_thinking": False}
                else:
                    req_kwargs["reasoning_effort"] = mode
                    merged_extra["chat_template_kwargs"] = {"enable_thinking": True}
            elif style == "qwen_chat_template":
                if mode == "off":
                    merged_extra["chat_template_kwargs"] = {"enable_thinking": False}
                else:
                    merged_extra["chat_template_kwargs"] = {
                        "enable_thinking": True,
                        "reasoning_effort": mode,
                    }
            elif style == "reasoning_effort":
                req_kwargs["reasoning_effort"] = "none" if mode == "off" else mode
            # style == "none": do not inject thinking params

        if self.extra_body:
            for k, v in self.extra_body.items():
                if (
                    k in merged_extra
                    and isinstance(merged_extra[k], dict)
                    and isinstance(v, dict)
                ):
                    merged_extra[k] = {**merged_extra[k], **copy.deepcopy(v)}
                else:
                    merged_extra[k] = copy.deepcopy(v)

        if merged_extra:
            req_kwargs["extra_body"] = merged_extra

        return req_kwargs

    def generation_config(self) -> dict[str, Any]:
        """返回当前客户端的生成配置字典（不含任何密钥）。"""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "thinking_mode": self.thinking_mode,
            "thinking_param_style": self.thinking_param_style,
            "extra_body": copy.deepcopy(self.extra_body) if self.extra_body is not None else None,
            "timeout_seconds": self.timeout_seconds,
        }

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """调用固定代码 LLM，遇到 429/限流/超时自动切换 Key 并指数退避重试。"""
        backoffs = [3, 8, 15, 30, 45]
        total_attempts = max(len(backoffs) + 1, len(self._clients) * 2)
        last_err: Exception | None = None
        t0 = time.monotonic()
        req_kwargs = self._build_request_kwargs(messages)

        for attempt in range(total_attempts):
            cur_idx = self._key_idx
            client = self._clients[cur_idx]
            try:
                resp = client.chat.completions.create(**req_kwargs)
                dt = round(time.monotonic() - t0, 2)
                choice = resp.choices[0]
                message = choice.message
                raw_text = message.content or ""
                clean_text, inline_thinking = strip_thinking_tags(raw_text)
                api_reasoning = _extract_message_reasoning(message)
                reasoning_content = api_reasoning or inline_thinking
                finish_reason = getattr(choice, "finish_reason", None)
                usage = getattr(resp, "usage", None)
                p_toks = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
                c_toks = int(usage.completion_tokens) if usage and usage.completion_tokens else 0
                r_toks = _extract_reasoning_tokens(usage)
                return {
                    "text": clean_text,
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "reasoning_content": reasoning_content,
                    "finish_reason": finish_reason,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "reasoning_tokens": r_toks,
                    "seconds": dt,
                    "key_index": cur_idx,
                    "retry_count": attempt,
                    "is_truncated": finish_reason == "length",
                }
            except Exception as exc:
                last_err = exc
                if attempt >= total_attempts - 1:
                    raise
                try:
                    self._clients[cur_idx].close()
                except Exception:
                    pass
                self._clients[cur_idx] = self._make_client(self.keys[cur_idx])
                self._key_idx = (cur_idx + 1) % len(self._clients)
                wait_s = backoffs[min(attempt, len(backoffs) - 1)]
                print(
                    f"  [LLM Retry {attempt + 1}/{total_attempts}] key#{cur_idx} "
                    f"{type(exc).__name__}: {str(exc)[:100]} -> switch to key#{self._key_idx} & sleep {wait_s}s",
                    flush=True,
                )
                time.sleep(wait_s)

        assert last_err is not None
        raise last_err


LLMCodeClient = GeminiCodeClient
