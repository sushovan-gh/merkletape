"""OpenAI Agents SDK adapter: record, replay, fork, guard and fault-inject SDK agents.

* RecordingModelProvider / RecordingModel implement the SDK's model-provider interface around
  any inner provider or Model (a real OpenAI model, or a local deterministic model). In replay
  and fork modes recorded responses are served and the inner model is never called.
* wrap_function_tool() wraps a FunctionTool (for example one made with @function_tool) so that
  the Runner's tool calls go through the boundary API with an explicit effect class (else
  IRREVERSIBLE). Tool failures, guard blocks and injected faults are returned to the model as
  error text, the SDK's own convention for failing tools.

Pass the provider in RunConfig(model_provider=..., tracing_disabled=True); call
disable_tracing() once so the SDK never exports traces. Runner.run (non-streamed) is supported;
Runner.run_streamed is not (stream_response raises NotImplementedError).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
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

require("agents", "openai_agents")

from agents import FunctionTool, ModelResponse, Usage, set_tracing_disabled  # noqa: E402
from agents.models.interface import Model, ModelProvider  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

NORMALIZER_NAME = "openai_agents.model"
NORMALIZER = {NORMALIZER_NAME: {"version": "1", "stripped_fields": [
    "id", "status", "response_id", "request_id", "metadata", "store", "extra_headers",
    "extra_query", "extra_body", "timeout", "retry",
]}}
_VOLATILE_SETTINGS = frozenset({
    "metadata", "store", "extra_headers", "extra_query", "extra_body", "timeout", "retry",
})
_ITEM_VOLATILE = ("id", "status")


def disable_tracing() -> None:
    """Keep the SDK from exporting traces (recordings stay local and offline)."""
    set_tracing_disabled(True)


def _clean_item(item: Any) -> Any:
    data = to_jsonable(item)
    if isinstance(data, Mapping):
        return {k: _clean_item(v) for k, v in data.items() if k not in _ITEM_VOLATILE}
    if isinstance(data, list):
        return [_clean_item(v) for v in data]
    return data


def _tool_view(tool: Any) -> dict[str, Any]:
    return {
        "name": getattr(tool, "name", type(tool).__name__),
        "schema_digest": payload_digest(to_jsonable(getattr(tool, "params_json_schema", None))),
    }


def normalize_request(
    *,
    model: str,
    system_instructions: str | None,
    input: Any,
    model_settings: Any,
    tools: list[Any],
    output_schema: Any,
    handoffs: list[Any],
) -> dict[str, Any]:
    settings = {
        k: v for k, v in (to_jsonable(model_settings) or {}).items()
        if v is not None and k not in _VOLATILE_SETTINGS
    }
    items = [{"type": "message", "role": "user", "content": input}] if isinstance(
        input, str
    ) else _clean_item(list(input))
    return {
        "provider": "openai-agents",
        "model": model,
        "system": system_instructions,
        "input": items,
        "params": {
            "settings": settings,
            "tools": [_tool_view(t) for t in tools],
            "output_schema": to_jsonable(output_schema.json_schema()) if output_schema else None,
            "handoffs": [getattr(h, "tool_name", str(h)) for h in handoffs],
        },
    }


def normalize_response(response: ModelResponse) -> dict[str, Any]:
    text: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    other: list[Any] = []
    for item in response.output:
        data = to_jsonable(item)
        kind = data.get("type")
        if kind == "message":
            for part in data.get("content", []):
                if part.get("type") == "output_text":
                    text.append(part.get("text", ""))
        elif kind == "function_call":
            tool_calls.append({"name": data["name"], "arguments": data.get("arguments", "")})
        else:
            other.append(_clean_item(data))
    usage = response.usage
    payload: dict[str, Any] = {
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "message": {
            "role": "assistant",
            "content_parts": [{"type": "text", "text": "".join(text)}] if text else [],
            "tool_calls": tool_calls,
        },
        "usage": {"input_tokens": int(usage.input_tokens),
                  "output_tokens": int(usage.output_tokens),
                  "total_tokens": int(usage.total_tokens)},
    }
    if other:
        payload["other_items"] = other
    return payload


def response_from_payload(payload: Mapping[str, Any], call_id: str) -> ModelResponse:
    msg = payload["message"]
    output: list[Any] = []
    text = "".join(p.get("text", "") for p in msg.get("content_parts", []))
    if text:
        output.append(ResponseOutputMessage(
            id=f"msg_{call_id}", type="message", role="assistant", status="completed",
            content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
        ))
    for i, tc in enumerate(msg.get("tool_calls", [])):
        output.append(ResponseFunctionToolCall(
            id=f"fc_{call_id}_{i}", call_id=f"call_{call_id}_{i}", type="function_call",
            name=tc["name"], arguments=tc["arguments"], status="completed",
        ))
    usage = payload.get("usage") or {}
    return ModelResponse(
        output=output,
        usage=Usage(requests=1, input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0)),
        response_id=None,
    )


class RecordingModel(Model):
    """Records (or serves) every get_response() of the wrapped model."""

    def __init__(self, session: Session, inner: Model | None, model_name: str) -> None:
        self.session = session
        self.inner = inner
        self.model_name = model_name

    async def get_response(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any,
        tools: list[Any],
        output_schema: Any,
        handoffs: list[Any],
        tracing: Any,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
    ) -> ModelResponse:
        request = normalize_request(
            model=self.model_name, system_instructions=system_instructions, input=input,
            model_settings=model_settings, tools=tools, output_schema=output_schema,
            handoffs=handoffs,
        )

        async def call() -> dict[str, Any]:
            if self.inner is None:
                raise RuntimeError("no inner model: this mode serves responses from the trace")
            response = await self.inner.get_response(
                system_instructions, input, model_settings, tools, output_schema, handoffs,
                tracing, previous_response_id=previous_response_id,
                conversation_id=conversation_id, prompt=prompt,
            )
            return normalize_response(response)

        payload = await self.session.allm(
            request, call, name=f"openai-agents:{self.model_name}", normalizer=NORMALIZER
        )
        return response_from_payload(payload, self.session.last_llm_call_id)

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise NotImplementedError("Runner.run_streamed is not supported; use Runner.run")
        yield  # pragma: no cover - makes this an async generator


class RecordingModelProvider(ModelProvider):
    """Model provider whose models record and replay through the session."""

    def __init__(self, session: Session, inner: ModelProvider | Model | None) -> None:
        self.session = session
        self.inner = inner

    def get_model(self, model_name: str | None) -> Model:
        inner: Model | None
        if isinstance(self.inner, ModelProvider):
            inner = self.inner.get_model(model_name)
        else:
            inner = self.inner
        return RecordingModel(self.session, inner, model_name or "default")


def wrap_function_tool(
    session: Session,
    tool: FunctionTool,
    *,
    effect: Effect | str = DEFAULT_EFFECT,
    state_probe: StateProbe | None = None,
    idempotency_key: IdempotencyKey | None = None,
    compensator: Compensator | None = None,
    errors_as_text: bool = True,
) -> FunctionTool:
    """Return a FunctionTool with the same name and JSON schema whose calls are recorded."""
    spec = session.register_tool(
        tool.name, effect=effect,
        schema={"name": tool.name, "params_json_schema": to_jsonable(tool.params_json_schema)},
        state_probe=state_probe, idempotency_key=idempotency_key, compensator=compensator,
    )

    async def on_invoke_tool(ctx: Any, input_json: str) -> Any:
        arguments = json.loads(input_json or "{}")

        async def execute(**args: Any) -> Any:
            return to_jsonable(await tool.on_invoke_tool(ctx, json.dumps(args)))

        try:
            return await session.ainvoke_tool(spec, execute, arguments)
        except Exception as exc:
            if not errors_as_text:
                raise
            return f"ERROR {type(exc).__name__}: {exc}"

    return FunctionTool(
        name=tool.name,
        description=tool.description,
        params_json_schema=tool.params_json_schema,
        on_invoke_tool=on_invoke_tool,
        strict_json_schema=tool.strict_json_schema,
    )
