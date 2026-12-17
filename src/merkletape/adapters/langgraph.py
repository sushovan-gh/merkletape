"""LangGraph adapter: record, replay, fork, guard and fault-inject LangGraph graphs.

* RecordingChatModel wraps the chat model bound to graph nodes. It is substitution-capable:
  in replay and fork modes the recorded response is served without calling the inner model
  (LangChain callbacks alone are observational and could not do that).
* wrap_tool() wraps a LangChain tool (or a plain function) so that ToolNode and custom nodes
  call it through the boundary API with an explicit effect class (else IRREVERSIBLE).

Requests are normalized to provider-neutral messages: LangChain message ids (random per run)
are excluded; tool-call ids are made deterministic (call_<llm call id>_<i>). Both sync
(invoke) and async (ainvoke) graph execution are supported.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from merkletape.adapters.base import require, to_jsonable
from merkletape.core.events import Effect
from merkletape.core.hashing import payload_digest
from merkletape.runtime.guard import DEFAULT_EFFECT
from merkletape.runtime.session import (
    Compensator,
    IdempotencyKey,
    Session,
    StateProbe,
)

require("langchain_core", "langgraph")
require("langgraph", "langgraph")

from langchain_core.callbacks import (  # noqa: E402
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import BaseTool, StructuredTool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from pydantic import ConfigDict, Field  # noqa: E402

NORMALIZER_NAME = "langchain.chat"
NORMALIZER = {NORMALIZER_NAME: {"version": "1", "stripped_fields": ["id", "response_metadata",
                                                                    "usage_metadata"]}}
_PARAM_KEYS = ("temperature", "top_p", "max_tokens", "seed", "tool_choice", "parallel_tool_calls")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def normalize_message(message: BaseMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message.type, "content": to_jsonable(message.content)}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = [
            {"name": tc["name"], "args": to_jsonable(tc.get("args", {})), "id": tc.get("id")}
            for tc in tool_calls
        ]
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id is not None:
        out["tool_call_id"] = tool_call_id
    name = getattr(message, "name", None)
    if name:
        out["name"] = name
    status = getattr(message, "status", None)
    if status and status != "success":
        out["status"] = status
    return out


def normalize_request(
    messages: Sequence[BaseMessage], kwargs: Mapping[str, Any], model: str
) -> dict[str, Any]:
    params: dict[str, Any] = {k: to_jsonable(kwargs[k]) for k in _PARAM_KEYS if k in kwargs}
    tools = kwargs.get("tools")
    params["tools_schema_digest"] = payload_digest(to_jsonable(tools)) if tools else None
    return {
        "provider": "langchain",
        "model": model,
        "params": params,
        "messages": [normalize_message(m) for m in messages],
    }


def normalize_response(message: BaseMessage) -> dict[str, Any]:
    text = _text(message.content)
    tool_calls = [
        {"name": tc["name"], "arguments": json.dumps(to_jsonable(tc.get("args", {})),
                                                    sort_keys=True)}
        for tc in getattr(message, "tool_calls", None) or []
    ]
    meta = getattr(message, "response_metadata", None) or {}
    finish = meta.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "finish_reason": finish,
        "message": {
            "role": "assistant",
            "content_parts": [{"type": "text", "text": text}] if text else [],
            "tool_calls": tool_calls,
        },
        "usage": {k: int(usage[k]) for k in ("input_tokens", "output_tokens", "total_tokens")
                  if usage.get(k) is not None},
    }


def response_message(payload: Mapping[str, Any], call_id: str) -> AIMessage:
    msg = payload["message"]
    text = "".join(p.get("text", "") for p in msg.get("content_parts", []))
    tool_calls = [
        {"name": tc["name"], "args": json.loads(tc["arguments"] or "{}"),
         "id": f"call_{call_id}_{i}", "type": "tool_call"}
        for i, tc in enumerate(msg.get("tool_calls", []))
    ]
    return AIMessage(
        content=text,
        tool_calls=tool_calls,
        response_metadata={"finish_reason": payload.get("finish_reason")},
    )


def _model_name(model: Any) -> str:
    for attr in ("model_name", "model"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return str(getattr(model, "_llm_type", type(model).__name__))


class RecordingChatModel(BaseChatModel):
    """A chat model that records (or serves) every call of the wrapped model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any
    session: Any = Field(exclude=True)
    model_label: str = ""
    stream_inner: bool = False

    @property
    def _llm_type(self) -> str:
        return "merkletape-recording"

    def _label(self) -> str:
        return self.model_label or _model_name(self.inner)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        formatted = [convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=formatted, **kwargs)

    def _inner_kwargs(self, stop: list[str] | None, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(kwargs)
        if stop is not None:
            out["stop"] = stop
        return out

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        session: Session = self.session
        request = normalize_request(messages, kwargs, self._label())
        inner_kwargs = self._inner_kwargs(stop, kwargs)

        def call() -> dict[str, Any]:
            if self.stream_inner:
                return _assemble(self.inner.stream(messages, **inner_kwargs))
            return normalize_response(self.inner.invoke(messages, **inner_kwargs))

        payload = session.llm(request, call, name=f"langchain:{self._label()}",
                              normalizer=NORMALIZER)
        message = response_message(payload, session.last_llm_call_id)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        session: Session = self.session
        request = normalize_request(messages, kwargs, self._label())
        inner_kwargs = self._inner_kwargs(stop, kwargs)

        async def call() -> dict[str, Any]:
            if self.stream_inner:
                chunks = [c async for c in self.inner.astream(messages, **inner_kwargs)]
                return _assemble(chunks)
            return normalize_response(await self.inner.ainvoke(messages, **inner_kwargs))

        payload = await session.allm(request, call, name=f"langchain:{self._label()}",
                                     normalizer=NORMALIZER)
        message = response_message(payload, session.last_llm_call_id)
        return ChatResult(generations=[ChatGeneration(message=message)])


def _assemble(chunks: Any) -> dict[str, Any]:
    """Fold streamed AIMessageChunks; chunking goes to obs.info, never into the hash."""
    from merkletape.runtime.session import OBS_INFO_KEY

    total: Any = None
    seen: list[Any] = []
    for chunk in chunks:
        seen.append({"content": to_jsonable(chunk.content),
                     "tool_call_chunks": to_jsonable(getattr(chunk, "tool_call_chunks", []))})
        total = chunk if total is None else total + chunk
    if total is None:
        total = AIMessage(content="")
    info = {"stream": {"chunks": len(seen), "chunk_digest": payload_digest(seen)}}
    return {**normalize_response(total), OBS_INFO_KEY: info}


def wrap_model(session: Session, model: Any, *, label: str = "", stream: bool = False) -> Any:
    """Wrap a LangChain chat model; stream=True consumes the inner model's token stream."""
    return RecordingChatModel(inner=model, session=session, model_label=label,
                              stream_inner=stream)


def wrap_tool(
    session: Session,
    tool: BaseTool | Callable[..., Any],
    *,
    effect: Effect | str = DEFAULT_EFFECT,
    state_probe: StateProbe | None = None,
    idempotency_key: IdempotencyKey | None = None,
    compensator: Compensator | None = None,
) -> StructuredTool:
    """Return a StructuredTool with the same name and schema whose calls are recorded."""
    base = tool if isinstance(tool, BaseTool) else StructuredTool.from_function(tool)
    schema = {"name": base.name, "args": to_jsonable(base.args)}
    spec = session.register_tool(
        base.name, effect=effect, schema=schema, state_probe=state_probe,
        idempotency_key=idempotency_key, compensator=compensator,
    )

    def run(**kwargs: Any) -> Any:
        return to_jsonable(base.invoke(kwargs))

    async def arun(**kwargs: Any) -> Any:
        return to_jsonable(await base.ainvoke(kwargs))

    def func(**kwargs: Any) -> Any:
        return session.invoke_tool(spec, run, kwargs)

    async def coroutine(**kwargs: Any) -> Any:
        return await session.ainvoke_tool(spec, arun, kwargs)

    return StructuredTool.from_function(
        func=func,
        coroutine=coroutine,
        name=base.name,
        description=base.description,
        args_schema=base.args_schema,
        infer_schema=False,
    )
