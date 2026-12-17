"""Raw MCP adapter: record, replay, fork, guard and fault-inject MCP tool calls.

Two entry points (docs/architecture.md section 1.4):

* MCPClientProxy wraps an MCP client object (mcp.Client or mcp.ClientSession over any transport:
  in-process, stdio, Streamable HTTP) and intercepts tools/list and tools/call.
* MCPJsonRpcProxy sits on raw JSON-RPC 2.0 messages (a send(message) -> response callable) for
  clients that speak the wire protocol themselves.

Both record tools/list as a READ_ONLY call (so the tool catalog, schemas and annotations are
served from the trace on replay) and every tools/call as a TOOL_CALL / TOOL_RESULT pair. The
JSON-RPC id, result _meta (server and session identifiers) and resultType are excluded from
the hashed payloads. Effect classes come from MCP tool annotations, which are untrusted hints:
readOnlyHint -> READ_ONLY; idempotentHint with destructiveHint false -> IDEMPOTENT; anything
else -> IRREVERSIBLE. A local effects mapping overrides them (the only way to get REVERSIBLE).

During OFFLINE_REPLAY nothing is sent to the MCP server: MCPClientProxy.open() does not even
connect, and every result comes from the trace.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

from merkletape.adapters.base import effect_override, to_jsonable
from merkletape.core.events import Effect
from merkletape.runtime.session import (
    Compensator,
    IdempotencyKey,
    Session,
    StateProbe,
    ToolSpec,
)

NORMALIZER = {"mcp.jsonrpc": {"version": "1", "stripped_fields": ["id", "_meta", "resultType"]}}
LIST_TOOLS = "mcp:tools/list"
#: JSON-RPC methods other than tools/* that only read server state.
READ_METHODS = frozenset({
    "initialize", "ping", "resources/list", "resources/read", "resources/templates/list",
    "prompts/list", "prompts/get", "completion/complete",
})
_STRIPPED = ("_meta", "meta", "resultType", "result_type")


def effect_from_annotations(annotations: Any) -> Effect:
    """Map MCP tool annotations (hints) onto an effect class; fail safe to IRREVERSIBLE."""
    ann = to_jsonable(annotations) or {}
    if not isinstance(ann, Mapping):
        return Effect.IRREVERSIBLE
    if ann.get("readOnlyHint", ann.get("read_only_hint")) is True:
        return Effect.READ_ONLY
    destructive = ann.get("destructiveHint", ann.get("destructive_hint"))
    if ann.get("idempotentHint", ann.get("idempotent_hint")) is True and destructive is False:
        return Effect.IDEMPOTENT
    return Effect.IRREVERSIBLE


def _strip(data: Any) -> Any:
    if isinstance(data, Mapping):
        return {k: v for k, v in data.items() if k not in _STRIPPED}
    return data


def normalize_tool(tool: Any) -> dict[str, Any]:
    data = _strip(to_jsonable(tool))
    out = {k: data[k] for k in ("name", "title", "description", "inputSchema", "outputSchema",
                                "annotations") if data.get(k) is not None}
    return out


def tool_schema(desc: Mapping[str, Any]) -> dict[str, Any]:
    """What tool_schema_digest covers for an MCP tool (description text excluded)."""
    return {
        "name": desc.get("name"),
        "inputSchema": desc.get("inputSchema"),
        "outputSchema": desc.get("outputSchema"),
    }


def normalize_result(result: Any) -> dict[str, Any]:
    data = _strip(to_jsonable(result))
    return {k: data[k] for k in ("content", "structuredContent", "isError") if k in data}


def _types() -> Any:
    try:
        import mcp.types as types
    except ImportError:  # pragma: no cover - the JSON-RPC proxy works without the SDK
        return None
    return types


class _Catalog:
    """Registers MCP tools with the session (shared by both proxies)."""

    def __init__(
        self,
        session: Session,
        *,
        effects: Mapping[str, Effect | str] | None,
        state_probes: Mapping[str, StateProbe] | None,
        idempotency_keys: Mapping[str, IdempotencyKey] | None,
        compensators: Mapping[str, Compensator] | None,
    ) -> None:
        self.session = session
        self.effects = dict(effects or {})
        self.state_probes = dict(state_probes or {})
        self.idempotency_keys = dict(idempotency_keys or {})
        self.compensators = dict(compensators or {})
        self.descriptors: dict[str, dict[str, Any]] = {}

    def register(self, desc: Mapping[str, Any]) -> ToolSpec:
        name = str(desc["name"])
        self.descriptors[name] = dict(desc)
        default = effect_from_annotations(desc.get("annotations"))
        return self.session.register_tool(
            name,
            effect=effect_override(name, self.effects, default),
            schema=tool_schema(desc),
            state_probe=self.state_probes.get(name),
            idempotency_key=self.idempotency_keys.get(name),
            compensator=self.compensators.get(name),
        )

    def spec(self, name: str) -> ToolSpec:
        spec = self.session.tools.get(name)
        if spec is None:  # called without a prior tools/list: fail-safe defaults
            spec = self.register({"name": name})
        return spec

    def list_spec(self) -> ToolSpec:
        return self.session.tools.get(LIST_TOOLS) or self.session.register_tool(
            LIST_TOOLS, effect=Effect.READ_ONLY, schema={"method": "tools/list"}
        )


class MCPClientProxy:
    """Recording proxy for an MCP client object with async list_tools() / call_tool()."""

    def __init__(
        self,
        session: Session,
        client: Any,
        *,
        effects: Mapping[str, Effect | str] | None = None,
        state_probes: Mapping[str, StateProbe] | None = None,
        idempotency_keys: Mapping[str, IdempotencyKey] | None = None,
        compensators: Mapping[str, Compensator] | None = None,
    ) -> None:
        self.session = session
        self.client = client
        session.normalizers.update(NORMALIZER)
        self.catalog = _Catalog(
            session, effects=effects, state_probes=state_probes,
            idempotency_keys=idempotency_keys, compensators=compensators,
        )

    @classmethod
    @contextlib.asynccontextmanager
    async def open(
        cls,
        session: Session,
        connect: Callable[[], Any],
        **kwargs: Any,
    ) -> AsyncIterator[MCPClientProxy]:
        """async with MCPClientProxy.open(rt, lambda: mcp.Client(server)) as client: ...

        connect() must return an async context manager yielding the client. It is entered only
        when the session can execute live (record, fork, shadow); offline replay never connects.
        """
        if not session.live_capable:
            yield cls(session, None, **kwargs)
            return
        async with connect() as client:
            yield cls(session, client, **kwargs)

    def _live_client(self) -> Any:
        if self.client is None:
            raise RuntimeError("no MCP connection: this mode serves results from the trace")
        return self.client

    async def list_tools(self) -> Any:
        async def execute() -> dict[str, Any]:
            listed = await self._live_client().list_tools()
            return {"tools": [normalize_tool(t) for t in listed.tools]}

        result = await self.session.ainvoke_tool(self.catalog.list_spec(), execute, {})
        for desc in result["tools"]:
            self.catalog.register(desc)
        types = _types()
        return types.ListToolsResult.model_validate(result) if types else result

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None, **options: Any
    ) -> Any:
        async def execute(**args: Any) -> dict[str, Any]:
            raw = await self._live_client().call_tool(name, args, **options)
            return normalize_result(raw)

        result = await self.session.ainvoke_tool(
            self.catalog.spec(name), execute, dict(arguments or {})
        )
        types = _types()
        return types.CallToolResult.model_validate(result) if types else result


Send = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]


class MCPJsonRpcProxy:
    """Recording proxy over raw JSON-RPC 2.0 messages.

    await proxy.request(message) returns the JSON-RPC response with the caller's id. Requests
    are recorded (tools/list, tools/call and other methods as "mcp:<method>"); notifications are
    forwarded only when the session can execute live.
    """

    def __init__(
        self,
        session: Session,
        send: Send | None,
        *,
        effects: Mapping[str, Effect | str] | None = None,
        state_probes: Mapping[str, StateProbe] | None = None,
        idempotency_keys: Mapping[str, IdempotencyKey] | None = None,
        compensators: Mapping[str, Compensator] | None = None,
    ) -> None:
        self.session = session
        self.send = send
        session.normalizers.update(NORMALIZER)
        self.catalog = _Catalog(
            session, effects=effects, state_probes=state_probes,
            idempotency_keys=idempotency_keys, compensators=compensators,
        )

    async def _forward(self, msg_id: Any, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if self.send is None:
            raise RuntimeError("no MCP transport: this mode serves results from the trace")
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params:
            message["params"] = dict(params)
        response = await self.send(message) or {}
        if "error" in response:
            return {"error": _strip(to_jsonable(response["error"]))}
        result = to_jsonable(response.get("result"))
        if method == "tools/call":
            return {"result": normalize_result(result)}
        if method == "tools/list":
            tools = [normalize_tool(t) for t in (result or {}).get("tools", [])]
            out: dict[str, Any] = {"tools": tools}
            if (result or {}).get("nextCursor"):
                out["nextCursor"] = result["nextCursor"]
            return {"result": out}
        return {"result": _strip(result)}

    async def request(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        method = str(message["method"])
        params = _strip(dict(message.get("params") or {}))
        if "id" not in message:  # notification: nothing to record or serve
            if self.session.live_capable and self.send is not None:
                await self.send(dict(message))
            return None
        msg_id = message["id"]
        if method == "tools/call":
            name = str(params["name"])
            extra = {k: v for k, v in params.items() if k not in ("name", "arguments")}

            async def call(**args: Any) -> dict[str, Any]:
                return await self._forward(
                    msg_id, method, {"name": name, "arguments": args, **extra}
                )

            body = await self.session.ainvoke_tool(
                self.catalog.spec(name), call, dict(params.get("arguments") or {})
            )
        elif method == "tools/list":
            async def listing(**args: Any) -> dict[str, Any]:
                return await self._forward(msg_id, method, args)

            body = await self.session.ainvoke_tool(self.catalog.list_spec(), listing, params)
            for desc in (body.get("result") or {}).get("tools", []):
                self.catalog.register(desc)
        else:
            tool = f"mcp:{method}"
            spec = self.session.tools.get(tool) or self.session.register_tool(
                tool,
                effect=Effect.READ_ONLY if method in READ_METHODS else effect_override(
                    tool, self.catalog.effects, Effect.IRREVERSIBLE
                ),
                schema={"method": method},
            )

            async def other(**args: Any) -> dict[str, Any]:
                return await self._forward(msg_id, method, args)

            body = await self.session.ainvoke_tool(spec, other, params)
        return {"jsonrpc": "2.0", "id": msg_id, **body}
