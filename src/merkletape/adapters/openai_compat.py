"""OpenAI-compatible chat-completions proxy (client.chat.completions.create).

Requests and responses are normalized into provider-neutral payloads. Volatile fields (auth,
request ids, idempotency keys, user tags, timeouts) are stripped before hashing and the list of
stripped fields is recorded in the manifest's normalizers section. The agent receives the same
reconstructed response object in record and replay mode, with deterministic tool-call ids.
Streaming (stream=True) is supported: the chunks are assembled into the same normalized
response as a non-streamed call, so chunk boundaries never affect event hashes. The chunk count
and a digest of the chunk sequence are kept as informational observation data (obs.info.stream)
and the agent receives the response re-chunked deterministically.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from merkletape.core.hashing import payload_digest
from merkletape.runtime.session import OBS_INFO_KEY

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


def assemble_stream(chunks: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold chat-completion chunks into one non-streamed response plus stream observation data."""
    seen: list[Any] = []
    role, finish = "assistant", None
    text: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    for raw in chunks:
        chunk = to_jsonable(raw)
        seen.append(chunk.get("choices"))
        if chunk.get("usage"):
            usage = dict(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            role = delta.get("role") or role
            if delta.get("content"):
                text.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(tc.get("index", 0)), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    message: dict[str, Any] = {"role": role, "content": "".join(text) or None}
    if calls:
        message["tool_calls"] = [
            {"type": "function", "function": calls[i]} for i in sorted(calls)
        ]
    response = {"choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": usage}
    info = {"stream": {"chunks": len(seen), "chunk_digest": payload_digest(seen)}}
    return response, info


def stream_object(payload: Mapping[str, Any], call_id: str, model: str) -> Any:
    """Deterministic re-chunking of a recorded response: one delta chunk, then the finish."""
    full = response_object(payload, call_id, model)
    msg = full["choices"][0]["message"]
    delta = AttrDict(role=msg["role"], content=msg.get("content"))
    if msg.get("tool_calls"):
        delta["tool_calls"] = [
            AttrDict(index=i, id=tc["id"], type="function", function=tc["function"])
            for i, tc in enumerate(msg["tool_calls"])
        ]
    base = {"id": full["id"], "object": "chat.completion.chunk", "model": model}
    yield AttrDict(base, choices=[AttrDict(index=0, delta=delta, finish_reason=None)])
    yield AttrDict(
        base, choices=[AttrDict(index=0, delta=AttrDict(),
                                finish_reason=full["choices"][0]["finish_reason"])],
        usage=full["usage"],
    )


class _Completions:
    def __init__(self, proxy: OpenAICompatProxy) -> None:
        self._proxy = proxy

    def create(self, **kwargs: Any) -> Any:
        p = self._proxy
        request = normalize_request(kwargs, p.provider)
        streamed = bool(kwargs.get("stream"))

        def call() -> dict[str, Any]:
            raw = p.client.chat.completions.create(**kwargs)
            if not streamed:
                return normalize_response(raw)
            assembled, info = assemble_stream(raw)
            return {**normalize_response(assembled), OBS_INFO_KEY: info}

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
        if streamed:
            return stream_object(response, p.session.last_llm_call_id, request["model"])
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
