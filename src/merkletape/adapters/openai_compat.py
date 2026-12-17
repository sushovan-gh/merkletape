"""OpenAI-compatible chat-completions proxy (client.chat.completions.create).

Requests and responses are normalized into provider-neutral payloads. Volatile fields (auth,
request ids, idempotency keys, user tags, timeouts) are stripped before hashing and the list of
stripped fields is recorded in the manifest's normalizers section. The agent receives the same
reconstructed response object in record and replay mode, with deterministic tool-call ids.
Streaming is not supported yet (milestone M5).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from merkletape.core.hashing import payload_digest

if TYPE_CHECKING:
    from merkletape.runtime.session import Session

NORMALIZER_NAME = "openai.chat"
NORMALIZER_VERSION = "1"
VOLATILE_FIELDS = (
    "extra_body",
    "extra_headers",
    "extra_query",
    "idempotency_key",
    "metadata",
    "store",
    "stream_options",
    "timeout",
    "user",
)
_HANDLED = frozenset(
    {"model", "messages", "temperature", "top_p", "max_tokens", "max_completion_tokens",
     "seed", "tools", "stream"}
)


class AttrDict(dict[str, Any]):
    """A dict that also allows attribute access, so it works both as a response object and as
    a message that can be sent back to an OpenAI-compatible client."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump(exclude_none=True)
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value


def _ppm(value: Any) -> int:
    return round(float(value) * 1_000_000)


def normalize_request(kwargs: Mapping[str, Any], provider: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if kwargs.get("temperature") is not None:
        params["temperature_ppm"] = _ppm(kwargs["temperature"])
    if kwargs.get("top_p") is not None:
        params["top_p_ppm"] = _ppm(kwargs["top_p"])
    max_tokens = kwargs.get("max_tokens", kwargs.get("max_completion_tokens"))
    if max_tokens is not None:
        params["max_tokens"] = int(max_tokens)
    if kwargs.get("seed") is not None:
        params["seed"] = int(kwargs["seed"])
    tools = kwargs.get("tools")
    params["tools_schema_digest"] = payload_digest(to_jsonable(tools)) if tools else None
    options = {
        k: to_jsonable(v)
        for k, v in kwargs.items()
        if k not in _HANDLED and k not in VOLATILE_FIELDS
    }
    return {
        "provider": provider,
        "model": str(kwargs.get("model", "")),
        "params": params,
        "messages": to_jsonable(list(kwargs.get("messages", []))),
        "request_options_digest": payload_digest(options),
    }


def normalize_response(raw: Any) -> dict[str, Any]:
    data = to_jsonable(raw)
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    tool_calls = [
        {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments", "")}
        for tc in (msg.get("tool_calls") or [])
    ]
    usage = {
        k: int(v)
        for k, v in (data.get("usage") or {}).items()
        if k in ("prompt_tokens", "completion_tokens", "total_tokens") and v is not None
    }
    return {
        "finish_reason": choice.get("finish_reason"),
        "message": {
            "role": msg.get("role", "assistant"),
            "content_parts": [{"type": "text", "text": content}] if content else [],
            "tool_calls": tool_calls,
        },
        "usage": usage,
    }


def response_object(payload: Mapping[str, Any], call_id: str, model: str) -> AttrDict:
    msg = payload["message"]
    text = "".join(p.get("text", "") for p in msg.get("content_parts", []))
    tool_calls = [
        AttrDict(
            id=f"call_{call_id}_{i}",
            type="function",
            function=AttrDict(name=tc["name"], arguments=tc["arguments"]),
        )
        for i, tc in enumerate(msg.get("tool_calls", []))
    ]
    message = AttrDict(role=msg.get("role", "assistant"), content=text or None)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return AttrDict(
        id=f"resp_{call_id}",
        object="chat.completion",
        model=model,
        choices=[AttrDict(index=0, finish_reason=payload.get("finish_reason"), message=message)],
        usage=AttrDict(payload.get("usage", {})),
    )


class _Completions:
    def __init__(self, proxy: OpenAICompatProxy) -> None:
        self._proxy = proxy

    def create(self, **kwargs: Any) -> AttrDict:
        if kwargs.get("stream"):
            raise NotImplementedError("streaming responses are not supported yet")
        p = self._proxy
        request = normalize_request(kwargs, p.provider)

        def call() -> dict[str, Any]:
            return normalize_response(p.client.chat.completions.create(**kwargs))

        response = p.session.llm(
            request,
            call,
            normalizer={
                NORMALIZER_NAME: {
                    "version": NORMALIZER_VERSION,
                    "stripped_fields": list(VOLATILE_FIELDS),
                }
            },
        )
        return response_object(response, p.session.last_llm_call_id, request["model"])


class _Chat:
    def __init__(self, proxy: OpenAICompatProxy) -> None:
        self.completions = _Completions(proxy)


class OpenAICompatProxy:
    def __init__(self, session: Session, client: Any, *, provider: str) -> None:
        self.session = session
        self.client = client
        self.provider = provider
        self.chat = _Chat(self)
