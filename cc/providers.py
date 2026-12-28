"""Bounded, direct HTTP adapters. No redirects, retries, logging, or vendor SDK."""

from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
from math import isfinite
import re
from socket import timeout as SocketTimeout
from time import perf_counter
from urllib.parse import urlsplit

_LIMIT = 8 * 1024 * 1024


class ProviderError(Exception):
    """Only public, static descriptions belong here. Never include response bodies."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def validate_base_url(url):
    """Return the API prefix, including its version if required by the provider."""
    try:
        url = url.strip()
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.port == 0
            or parts.netloc.endswith(":")
            or not re.fullmatch(r"[A-Za-z0-9._:~\[\]-]+", parts.netloc)
            or not url.isascii()
            or re.search(r"[\x00-\x20\x7f?#\\]", url)
        ):
            raise ValueError
        return url.rstrip("/")
    except (TypeError, AttributeError, ValueError):
        raise ProviderError(
            "config", "请输入 HTTP(S) 接口根地址，不含用户名、密码、查询参数或片段。"
        ) from None


def _request(cfg, messages, budget):
    provider, model = cfg.get("provider", "openai"), cfg.get("model")
    prefix = urlsplit(validate_base_url(cfg.get("base_url")))
    key = cfg.get("api_key") or ""
    if key and prefix.scheme == "http" and prefix.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ProviderError("config", "携带密钥时请使用 HTTPS 或本机回环地址。")
    if not isinstance(key, str) or (key and not re.fullmatch(r"[!-~]+", key)):
        raise ProviderError("config", "API 密钥含有无效字符。")
    if not isinstance(model, str) or not model.strip() or type(budget) is not int or budget < 1:
        raise ProviderError("config", "请检查模型 ID 和生成上限。")
    temp = cfg.get("temperature")
    stream = provider == "openai" and bool(cfg.get("stream"))
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if key:
        if provider == "anthropic":
            headers["x-api-key"] = key
        elif provider == "gemini":
            headers["x-goog-api-key"] = key
        else:
            headers["Authorization"] = "Bearer " + key
    if provider == "openai":
        path = "/chat/completions"
        limit = cfg.get("token_param") or "max_tokens"
        if limit not in ("max_tokens", "max_completion_tokens"):
            raise ProviderError("config", "请检查生成上限字段。")
        body = {"model": model, "messages": messages, "stream": stream, limit: budget}
        if stream:
            body["stream_options"] = {"include_usage": True}
    elif provider == "responses":
        path = "/responses"
        body = {"model": model, "input": messages, "max_output_tokens": budget, "store": False}
    elif provider in ("anthropic", "gemini"):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        if provider == "anthropic":
            path = "/messages"
            headers["anthropic-version"] = "2023-06-01"
            body = {"model": model, "messages": turns, "max_tokens": budget}
            if system:
                body["system"] = system
        else:
            model = model.removeprefix("models/")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):
                raise ProviderError("config", "请输入 Gemini 模型 ID。")
            path = "/models/" + model + ":generateContent"
            contents = [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in turns
            ]
            body = {"contents": contents, "generationConfig": {"maxOutputTokens": budget}}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
    else:
        raise ProviderError("config", "未知模型接口类型。")
    effort = cfg.get("effort")
    if effort:
        if provider == "openai":
            body["reasoning_effort"] = effort
        elif provider == "responses":
            body["reasoning"] = {"effort": effort}
        elif provider == "anthropic":
            body["output_config"] = {"effort": effort}
    if temp is not None:
        body.get("generationConfig", body)["temperature"] = temp
    return (
        prefix,
        prefix.path + path,
        headers,
        json.dumps(body, ensure_ascii=False, allow_nan=False).encode(),
    )


def _count(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _usage(provider, data):
    usage = data.get("usage") or {}
    if provider == "openai":
        prompt, generated = usage.get("prompt_tokens"), usage.get("completion_tokens")
        read = (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens", usage.get("prompt_cache_hit_tokens")
        )
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    elif provider == "responses":
        prompt, generated = usage.get("input_tokens"), usage.get("output_tokens")
        read = (usage.get("input_tokens_details") or {}).get("cached_tokens")
        reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    elif provider == "anthropic":
        prompt, generated = usage.get("input_tokens"), usage.get("output_tokens")
        read = usage.get("cache_read_input_tokens")
        if _count(prompt) is not None:
            prompt += (_count(read) or 0) + (_count(usage.get("cache_creation_input_tokens")) or 0)
        reasoning = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    else:
        usage = data.get("usageMetadata") or {}
        prompt, read = usage.get("promptTokenCount"), usage.get("cachedContentTokenCount")
        reasoning = usage.get("thoughtsTokenCount")
        visible = usage.get("candidatesTokenCount")
        generated = None if visible is None and reasoning is None else (visible or 0) + (reasoning or 0)
    return dict(
        prompt_tokens=_count(prompt),
        completion_tokens=_count(generated),
        cached_tokens=_count(read),
        reasoning_tokens=_count(reasoning),
    )


def _finish(reason):
    if not isinstance(reason, str) or not reason:
        raise ProviderError("protocol", "响应缺少结束原因，请检查接口类型或上游连接。")
    if reason in ("stop", "completed", "end_turn", "stop_sequence", "STOP"):
        return "stop"
    if reason in (
        "length",
        "max_tokens",
        "max_output_tokens",
        "MAX_TOKENS",
        "model_context_window_exceeded",
    ):
        return "length"
    if reason in ("content_filter", "SAFETY", "RECITATION", "refusal", "blocked"):
        return "filtered"
    return "other"


def _check(data):
    if not isinstance(data, dict):
        raise ValueError
    if data.get("error") is not None:
        raise ProviderError("protocol", "模型服务返回错误事件，请检查模型、额度与接口参数。")


def _reported(data):
    label = data.get("model") or data.get("modelVersion")
    return label if isinstance(label, str) and 0 < len(label) <= 160 and label.isprintable() else None


def _parse(provider, data):
    _check(data)
    if provider == "openai":
        choice = data["choices"][0]
        msg = choice["message"]
        text = msg.get("content") or ""
        reason = "refusal" if msg.get("refusal") else choice.get("finish_reason")
    elif provider == "responses":
        reason = data["status"]
        if reason == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason") or "incomplete"
        elif reason != "completed":
            raise ProviderError("protocol", "Responses 请求未完成。")
        parts = [p for item in data["output"] if item.get("type") == "message" for p in item["content"]]
        text = "".join(p["text"] for p in parts if p["type"] == "output_text")
        if any(p["type"] == "refusal" for p in parts):
            reason = "refusal"
    elif provider == "anthropic":
        text = "".join(p["text"] for p in data["content"] if p["type"] == "text")
        reason = data["stop_reason"]
    else:
        if (data.get("promptFeedback") or {}).get("blockReason"):
            text, reason = "", "blocked"
        else:
            candidate = data["candidates"][0]
            text = "".join(
                p.get("text", "")
                for p in (candidate.get("content") or {}).get("parts", [])
                if not p.get("thought")
            )
            reason = candidate["finishReason"]
    if not isinstance(text, str):
        raise ValueError
    return dict(
        text=text,
        reported_model=_reported(data),
        finish_reason=_finish(reason),
        first_ms=None,
        **_usage(provider, data),
    )


def _elapsed(start):
    return round((perf_counter() - start) * 1000)


def _stream(response, start, timeout):
    """Parse Chat Completions SSE. Exclude role, tool and reasoning events from TTFT."""
    remaining, first, reason = _LIMIT, None, None
    usage, content = {}, []
    refused = False
    reported = None
    while True:
        if perf_counter() - start > timeout:
            raise TimeoutError
        line = response.readline(remaining + 1)
        if not line:
            raise ProviderError("protocol", "流式响应中断，未收到结束标记。")
        remaining -= len(line)
        if remaining < 0:
            raise ProviderError("protocol", "模型响应超过 8 MiB。")
        if not line.startswith(b"data:"):
            continue
        value = line[5:].strip()
        if value == b"[DONE]":
            break
        if not value:
            continue
        event = json.loads(value)
        _check(event)
        reported = _reported(event) or reported
        usage.update(event.get("usage") or {})
        for choice in event.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            reason = choice.get("finish_reason") or reason
            delta = choice.get("delta") or {}
            refused = refused or bool(delta.get("refusal"))
            chunk = delta.get("content")
            if chunk:
                if first is None:
                    first = _elapsed(start)
                content.append(chunk)
    return dict(
        text="".join(content),
        first_ms=first,
        reported_model=reported,
        finish_reason=_finish("refusal" if refused else reason),
        **_usage("openai", {"usage": usage}),
    )


def _http_error(status):
    if 300 <= status < 400:
        return ProviderError("http", "已拒绝重定向，请配置最终 API 根地址。")
    if status in (401, 403):
        return ProviderError("auth", "认证失败，请检查密钥与模型权限。")
    if status == 429:
        return ProviderError("rate_limit", "请求受限，请检查调用频率和可用额度。")
    if status in (408, 504):
        return ProviderError("timeout", "模型服务或网关超时。")
    if status == 404:
        return ProviderError("http", "HTTP 404，请检查 API 根地址、版本和模型 ID。")
    return ProviderError("http", f"模型服务返回 HTTP {status}，请检查接口参数、模型上下文和服务状态。")


def call(config, messages, max_tokens):
    """Make exactly one request. A missing usage field or unsupported TTFT is None."""
    try:
        timeout = float(config.get("timeout", 120))
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError
        prefix, path, headers, body = _request(config, messages, max_tokens)
    except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
        raise ProviderError("config", "请检查接口配置、消息和超时参数。") from None
    connection = HTTPSConnection if prefix.scheme == "https" else HTTPConnection
    conn = connection(prefix.hostname, prefix.port, timeout=timeout)
    start = perf_counter()
    try:
        conn.request("POST", path, body, headers)
        with conn.getresponse() as response:
            if not 200 <= response.status < 300:
                raise _http_error(response.status)
            provider = config.get("provider", "openai")
            mime = response.getheader("Content-Type", "").split(";")[0].strip().lower()
            if provider == "openai" and mime == "text/event-stream":
                result = _stream(response, start, timeout)
            else:
                raw = response.read(_LIMIT + 1)
                if len(raw) > _LIMIT:
                    raise ProviderError("protocol", "模型响应超过 8 MiB。")
                result = _parse(provider, json.loads(raw))
        if perf_counter() - start > timeout:
            raise TimeoutError
        result["latency_ms"] = _elapsed(start)
        if config.get("api_key"):
            result["text"] = result["text"].replace(config["api_key"], "[redacted]")
            if result.get("reported_model") and config["api_key"] in result["reported_model"]:
                result["reported_model"] = None
        return result
    except (SocketTimeout, TimeoutError):
        raise ProviderError("timeout", "模型请求超时，请检查服务状态或增加超时秒数。") from None
    except (OSError, HTTPException):
        raise ProviderError("network", "连接模型服务失败，请检查地址、网络、证书或本机隧道。") from None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError):
        raise ProviderError("protocol", "无法解析模型响应，请检查接口类型或流式兼容性。") from None
    finally:
        conn.close()
