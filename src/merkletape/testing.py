"""A deterministic, scripted OpenAI-compatible fake client for tests, examples and benchmarks."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

Policy = Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]]


class _Completions:
    def __init__(self, client: ScriptedChatClient) -> None:
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return self._stream(self._complete(kwargs))
        return self._complete(kwargs)

    def _stream(self, full: dict[str, Any]) -> Any:
        """Chunk the response like a streaming provider; chunk_size sets the boundaries."""
        size = self._client.chunk_size
        choice = full["choices"][0]
        msg = choice["message"]
        text = msg.get("content") or ""
        base = {"id": full["id"], "object": "chat.completion.chunk", "model": full["model"]}
        pieces = [text[i:i + size] for i in range(0, len(text), size)] if text else []
        for i, piece in enumerate(pieces):
            delta: dict[str, Any] = {"content": piece}
            if i == 0:
                delta["role"] = "assistant"
            yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        for i, tc in enumerate(msg.get("tool_calls") or []):
            yield {**base, "choices": [{"index": 0, "finish_reason": None, "delta": {
                "tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                "function": tc["function"]}]}}]}
        yield {**base, "choices": [{"index": 0, "delta": {},
                                    "finish_reason": choice["finish_reason"]}],
               "usage": full["usage"]}

    def _complete(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._client.calls += 1
        reply = self._client.policy(kwargs.get("messages", []))
        message: dict[str, Any] = {"role": "assistant", "content": reply.get("content")}
        tool_calls = reply.get("tool_calls") or []
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": f"provider-{self._client.calls}-{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)},
                }
                for i, (name, args) in enumerate(tool_calls)
            ]
        return {
            "id": f"provider-response-{self._client.calls}",
            "model": kwargs.get("model", "scripted"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "message": message,
                }
            ],
            "usage": {"prompt_tokens": len(kwargs.get("messages", [])), "completion_tokens": 1},
        }


class _Chat:
    def __init__(self, client: ScriptedChatClient) -> None:
        self.completions = _Completions(client)


class ScriptedChatClient:
    """policy(messages) returns {"content": str} or {"tool_calls": [(name, args_dict), ...]}."""

    def __init__(self, policy: Policy, *, chunk_size: int = 4) -> None:
        self.policy = policy
        self.chunk_size = chunk_size
        self.calls = 0
        self.chat = _Chat(self)
