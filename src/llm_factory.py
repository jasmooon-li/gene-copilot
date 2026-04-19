"""OpenAI 协议兼容的 Chat 模型工厂：通过环境变量切换厂商，无需改业务代码。

统一约定（所有厂商共用变量名，避免 OPENAI_* / DASHSCOPE_* 混用）：

- API_KEY：调用大模型的密钥（OpenAI、百炼、自建网关均用此名）。
- MODEL：模型 ID；可不设，则按 LLM_PROVIDER 使用内置默认值。
- BASE_URL：OpenAI 兼容 API 根地址；openai 不设则走 OpenAI 官方，填写则走任意兼容网关（如 https://openrouter.ai/api/v1）；dashscope 不设则走百炼默认；custom 必填。
- LLM_PROVIDER：openai | dashscope | custom，默认 openai。

可选：
- ENABLE_THINKING：为 true/1/yes/on 时，在 dashscope 下向请求体注入 enable_thinking（百炼深度思考）。
- EXTRA_BODY_JSON：JSON 对象字符串，合并进 extra_body（任意厂商扩展字段）。
- LLM_HTTP_PROXY：优先使用的 HTTPS 代理 URL（如 http://127.0.0.1:7890）。
  未设置时仍会依次尝试环境变量：OPENAI_PROXY、HTTPS_PROXY、HTTP_PROXY、ALL_PROXY（与 curl/系统代理习惯一致）。
- LLM_TIMEOUT：单次请求超时秒数（浮点）；未设且使用自定义 BASE_URL 时，内部默认 120 秒。
- LLM_MAX_RETRIES：失败重试次数（整数）。
- LLM_FORCE_ENV_PROXY：设为 true 时，即使未配置 BASE_URL 也强制用带 trust_env 的 httpx 客户端（一般不必）。

说明：使用 OpenRouter 等境外 BASE_URL 时，会显式创建 OpenAI SDK 推荐的 DefaultHttpxClient，并开启 trust_env，
以便 .env 或系统中的 HTTPS_PROXY 等变量生效（仅写 LLM_HTTP_PROXY 也可）。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

from langchain_openai import ChatOpenAI

_DASHSCOPE_DEFAULT_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 与 openai.DefaultHttpxClient 默认接近；自定义 BASE_URL 时避免过短导致弱网误判为 Connection error
_DEFAULT_THIRD_PARTY_TIMEOUT = 120.0


def _truthy(val: Optional[str]) -> bool:
    if val is None:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _parse_extra_body_json() -> Dict[str, Any]:
    raw = (os.getenv("EXTRA_BODY_JSON") or "").strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError("EXTRA_BODY_JSON must be valid JSON object") from e
    if not isinstance(obj, dict):
        raise ValueError("EXTRA_BODY_JSON must be a JSON object")
    return dict(obj)


def _merge_extra_body(*parts: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    out: Dict[str, Any] = {}
    for p in parts:
        if p:
            out.update(p)
    return out or None


def _default_model(provider: str) -> str:
    if provider == "dashscope":
        return "qwen-plus"
    return "gpt-4o-mini"


def _pick_proxy_url() -> Optional[str]:
    """显式代理 URL：项目变量优先，其次常见系统/终端代理环境变量。"""
    for key in (
        "LLM_HTTP_PROXY",
        "OPENAI_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
    ):
        v = (os.getenv(key) or "").strip()
        if v:
            return v
    return None


def _effective_timeout_seconds() -> float:
    raw = (os.getenv("LLM_TIMEOUT") or "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return _DEFAULT_THIRD_PARTY_TIMEOUT


def _wants_custom_httpx_stack() -> bool:
    """第三方网关或显式要求时，使用带 trust_env 的 DefaultHttpxClient，保证 HTTPS_PROXY 等生效。"""
    if _truthy(os.getenv("LLM_FORCE_ENV_PROXY")):
        return True
    if _pick_proxy_url():
        return True
    provider = (os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    if provider in ("custom", "dashscope"):
        return True
    if (os.getenv("BASE_URL") or "").strip():
        return True
    return False


@lru_cache(maxsize=16)
def _cached_sync_httpx(
    proxy_marker: str,
    timeout_s: str,
) -> Any:
    from openai import DefaultHttpxClient

    proxy: str | None = None if proxy_marker == "__none__" else proxy_marker
    timeout = float(timeout_s)
    kw: Dict[str, Any] = {"timeout": timeout, "trust_env": True}
    if proxy:
        kw["proxy"] = proxy
    return DefaultHttpxClient(**kw)


@lru_cache(maxsize=16)
def _cached_async_httpx(proxy_marker: str, timeout_s: str) -> Any:
    from openai import DefaultAsyncHttpxClient

    proxy: str | None = None if proxy_marker == "__none__" else proxy_marker
    timeout = float(timeout_s)
    kw: Dict[str, Any] = {"timeout": timeout, "trust_env": True}
    if proxy:
        kw["proxy"] = proxy
    return DefaultAsyncHttpxClient(**kw)


def _httpx_clients_for_llm() -> Tuple[Any, Any]:
    proxy = _pick_proxy_url()
    marker = "__none__" if not proxy else proxy
    ts = str(_effective_timeout_seconds())
    return _cached_sync_httpx(marker, ts), _cached_async_httpx(marker, ts)


def resolve_llm_env() -> Dict[str, Any]:
    """解析当前环境，返回构建 ChatOpenAI 用的关键字参数（不含 temperature）。"""
    provider = (os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    api_key = (os.getenv("API_KEY") or "").strip() or None
    model_raw = (os.getenv("MODEL") or "").strip()
    model = model_raw or _default_model(provider)
    extra = _parse_extra_body_json()

    if provider == "dashscope":
        base_url = (os.getenv("BASE_URL") or "").strip() or _DASHSCOPE_DEFAULT_BASE
        if _truthy(os.getenv("ENABLE_THINKING")):
            extra = dict(extra)
            extra.setdefault("enable_thinking", True)
        return {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "extra_body": _merge_extra_body(extra),
        }

    if provider == "custom":
        base_url = (os.getenv("BASE_URL") or "").strip()
        if not base_url:
            raise ValueError(
                "LLM_PROVIDER=custom 时必须设置 BASE_URL（OpenAI 兼容 API 根路径）"
            )
        return {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "extra_body": _merge_extra_body(extra),
        }

    # openai (default)
    base_url = (os.getenv("BASE_URL") or "").strip() or None
    kwargs: Dict[str, Any] = {"model": model, "extra_body": _merge_extra_body(extra)}
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return kwargs


def is_llm_credentials_configured() -> bool:
    """用于 UI / 启动前检查：是否配置了 API_KEY。"""
    return bool((os.getenv("API_KEY") or "").strip())


def get_chat_llm(*, temperature: float) -> ChatOpenAI:
    """返回配置好的 ChatOpenAI；密钥与端点仅来自环境变量。"""
    cfg = resolve_llm_env()
    extra_body = cfg.pop("extra_body", None)
    kwargs: Dict[str, Any] = {k: v for k, v in cfg.items() if v is not None}
    kwargs["temperature"] = temperature
    if extra_body is not None:
        kwargs["extra_body"] = extra_body

    retries_raw = (os.getenv("LLM_MAX_RETRIES") or "").strip()
    if retries_raw:
        try:
            kwargs["max_retries"] = int(retries_raw)
        except ValueError:
            pass

    if _wants_custom_httpx_stack():
        sync_c, async_c = _httpx_clients_for_llm()
        kwargs["http_client"] = sync_c
        kwargs["http_async_client"] = async_c
        # 自定义 client 时不要再用 openai_proxy，避免 LangChain 重复建 client
        kwargs.pop("openai_proxy", None)
        # 让 OpenAI SDK 与 httpx 使用一致的超时（自定义 BASE_URL 时默认 120s）
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = _effective_timeout_seconds()
    else:
        timeout_raw = (os.getenv("LLM_TIMEOUT") or "").strip()
        if timeout_raw:
            try:
                kwargs["timeout"] = float(timeout_raw)
            except ValueError:
                pass
        proxy = _pick_proxy_url()
        if proxy:
            kwargs["openai_proxy"] = proxy

    return ChatOpenAI(**kwargs)
