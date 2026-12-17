"""The three workloads implemented once per framework (section 5.1): raw MCP (a hand-written
loop over an MCP client plus an in-process MCP server), LangGraph and the OpenAI Agents SDK.

make_agent(framework, workload) returns agent(rt, task_input). With rt=None the agent runs
the plain framework without merkletape (the overhead baseline); with a session it goes
through the framework's merkletape adapter. Models are deterministic local stubs that follow
the workload's scripted policy, so no API key or network access is needed.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from typing import Any

from merkletape.bench.workloads import (
    Decision,
    GlueDef,
    History,
    Knobs,
    Workload,
    make_workload,
    system_prompt,
)
from merkletape.core.events import Effect
from merkletape.runtime.session import Session

FRAMEWORKS = ("mcp", "langgraph", "openai_agents")
MODEL = "scripted-1"
Agent = Callable[[Session | None, Any], Any]
Call = Callable[[str, dict[str, Any]], Awaitable[Any]]


def _error_text(exc: BaseException) -> str:
    return f"ERROR {type(exc).__name__}: {exc}"


def _decide(policy: Callable[[History], Decision], history: History) -> tuple[str, list[Any]]:
    d = policy(history)
    return str(d.get("content") or ""), list(d.get("tool_calls") or [])


# == raw MCP =====================================================================================


def _snake(annotations: Mapping[str, bool]) -> dict[str, bool]:
    names = {"readOnlyHint": "read_only_hint", "destructiveHint": "destructive_hint",
             "idempotentHint": "idempotent_hint", "openWorldHint": "open_world_hint"}
    return {names[k]: v for k, v in annotations.items()}


def mcp_server(wl: Workload) -> Any:
    import mcp.types as types
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(f"merkletape-bench-{wl.name}")
    for t in wl.tools:
        server.tool(
            name=t.name, description=t.description, structured_output=True,
            annotations=types.ToolAnnotations.model_validate(_snake(t.annotations)),
        )(t.fn)
    return server


def _glue_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    import inspect

    props: dict[str, Any] = {}
    for p in inspect.signature(fn).parameters.values():
        ann = p.annotation if isinstance(p.annotation, str) else getattr(
            p.annotation, "__name__", "str")
        props[p.name] = {"type": "integer" if ann == "int" else "string"}
    return {"type": "object", "properties": props, "required": list(props)}


def _mcp_content(result: Any) -> str:
    structured = getattr(result, "structured_content", None)
    text = "".join(getattr(c, "text", "") for c in getattr(result, "content", None) or [])
    if getattr(result, "is_error", False):
        return f"ERROR {text}"
    if structured is not None:
        return json.dumps(structured, sort_keys=True)
    return text


def _openai_history(messages: Sequence[Mapping[str, Any]]) -> History:
    out: History = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            calls = [{"name": tc["function"]["name"],
                      "args": json.loads(tc["function"]["arguments"] or "{}")}
                     for tc in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": m.get("content"), "tool_calls": calls})
        elif role == "tool":
            out.append({"role": "tool", "name": m.get("name"), "content": m.get("content")})
        else:
            out.append({"role": role, "content": m.get("content")})
    return out


def _collect_stream(chunks: Any) -> dict[str, Any]:
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    for chunk in chunks:
        for choice in chunk["choices"]:
            delta = choice["delta"]
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        msg["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"]}}
            for _, c in sorted(calls.items())
        ]
    return msg


def _as_dict(message: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        msg["tool_calls"] = [
            {"id": tc["id"], "type": "function",
             "function": {"name": tc["function"]["name"],
                          "arguments": tc["function"]["arguments"]}}
            for tc in message["tool_calls"]
        ]
    return msg


async def _run_mcp(rt: Session | None, wl: Workload, knobs: Knobs, stats: dict[str, int]) -> Any:
    from mcp import Client

    from merkletape.adapters.mcp import MCPClientProxy
    from merkletape.testing import ScriptedChatClient

    server = mcp_server(wl)

    def connect() -> Any:
        stats["connections"] = stats.get("connections", 0) + 1
        return Client(server)

    prompt = system_prompt(knobs)
    chat = ScriptedChatClient(lambda msgs: wl.policy(_openai_history(msgs)),
                              chunk_size=knobs.chunk_size)
    llm = rt.wrap_llm(chat) if rt is not None else chat
    effects = {t.name: t.effect for t in wl.tools if t.effect is Effect.REVERSIBLE}
    probes = {t.name: t.probe for t in wl.tools if t.probe is not None}
    comps = {t.name: t.compensator for t in wl.tools if t.compensator is not None}

    async def session_body(client: Any) -> Any:
        listed = await client.list_tools()
        visible = {t.name for t in wl.tools if t.visible}

        async def call(name: str, args: dict[str, Any]) -> Any:
            return _mcp_content(await client.call_tool(name, args))

        glue = {g.name: g.build(call) for g in wl.glue}
        tools_param = [
            {"type": "function", "function": {"name": t.name, "description": t.description or "",
                                              "parameters": t.input_schema}}
            for t in listed.tools if t.name in visible
        ] + [
            {"type": "function", "function": {"name": g.name, "description": g.description,
                                              "parameters": _glue_schema(glue[g.name])}}
            for g in wl.glue
        ]

        async def execute(tc: Mapping[str, Any]) -> str:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"] or "{}")
            try:
                if name in glue:
                    out = await glue[name](**args)
                    return out if isinstance(out, str) else json.dumps(out, sort_keys=True)
                return await call(name, args)
            except Exception as exc:
                return _error_text(exc)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": wl.request},
        ]
        for _ in range(16):
            kwargs: dict[str, Any] = {"model": MODEL, "messages": messages, "tools": tools_param}
            if knobs.drift:
                kwargs["temperature"] = 0.0
            if knobs.stream:
                msg = _collect_stream(llm.chat.completions.create(stream=True, **kwargs))
            else:
                msg = _as_dict(llm.chat.completions.create(**kwargs)["choices"][0]["message"])
            messages.append(msg)
            if not msg.get("tool_calls"):
                return {"answer": msg.get("content")}
            outs = await asyncio.gather(*(execute(tc) for tc in msg["tool_calls"]))
            for tc, out in zip(msg["tool_calls"], outs, strict=True):
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "name": tc["function"]["name"], "content": out})
        return {"answer": None}

    if knobs.jsonrpc:
        return await _jsonrpc_session(rt, connect, effects, probes, comps, session_body)
    if rt is None:
        async with connect() as client:
            return await session_body(client)
    async with MCPClientProxy.open(rt, connect, effects=effects, state_probes=probes,
                                   compensators=comps) as proxy:
        return await session_body(proxy)


class _JsonRpcClient:
    """Minimal client that speaks raw JSON-RPC through a send() callable. Request ids are random
    per request, as many clients generate them."""

    def __init__(self, send: Callable[[dict[str, Any]], Awaitable[Any]]) -> None:
        self.send = send

    async def _request(self, method: str, params: dict[str, Any]) -> Any:
        import secrets

        response = await self.send({"jsonrpc": "2.0", "id": secrets.token_hex(4),
                                    "method": method, "params": params})
        if "error" in response:
            raise RuntimeError(str(response["error"].get("message")))
        return response["result"]

    async def list_tools(self) -> Any:
        import mcp.types as types

        return types.ListToolsResult.model_validate(await self._request("tools/list", {}))

    async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        import mcp.types as types

        result = await self._request("tools/call", {"name": name, "arguments": args})
        return types.CallToolResult.model_validate(result)


async def _jsonrpc_session(
    rt: Session | None, connect: Callable[[], Any], effects: Any, probes: Any, comps: Any,
    body: Callable[[Any], Awaitable[Any]],
) -> Any:
    """Raw JSON-RPC path: a bridge stamps a per-connection session id into every result's
    _meta (as Streamable HTTP servers expose a session id). MCPJsonRpcProxy excludes both."""
    import secrets

    from merkletape.adapters.mcp import MCPJsonRpcProxy

    async def run(client: Any) -> Any:
        session_id = secrets.token_hex(8)

        async def bridge(message: dict[str, Any]) -> dict[str, Any]:
            params = message.get("params") or {}
            if message["method"] == "tools/list":
                raw = await client.list_tools()
            else:
                raw = await client.call_tool(params["name"], params.get("arguments") or {})
            result = raw.model_dump(mode="json", by_alias=True, exclude_none=True)
            result.setdefault("_meta", {})["sessionId"] = session_id
            return {"jsonrpc": "2.0", "id": message["id"], "result": result}

        if rt is None:
            return await body(_JsonRpcClient(bridge))
        proxy = MCPJsonRpcProxy(rt, bridge, effects=effects, state_probes=probes,
                                compensators=comps)
        return await body(_JsonRpcClient(proxy.request))

    if rt is not None and not rt.live_capable:
        proxy = MCPJsonRpcProxy(rt, None, effects=effects, state_probes=probes,
                                compensators=comps)
        return await body(_JsonRpcClient(proxy.request))
    async with connect() as client:
        return await run(client)


# == LangGraph ===================================================================================


def _lc_history(messages: Sequence[Any]) -> History:
    out: History = []
    for m in messages:
        if m.type == "ai":
            out.append({"role": "assistant", "content": m.content,
                        "tool_calls": [{"name": tc["name"], "args": tc["args"]}
                                       for tc in m.tool_calls]})
        elif m.type == "tool":
            out.append({"role": "tool", "name": m.name, "content": m.content})
        else:
            out.append({"role": {"human": "user"}.get(m.type, m.type), "content": m.content})
    return out


def scripted_chat_model(policy: Callable[[History], Decision], chunk_size: int = 4) -> Any:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    class ScriptedChatModel(BaseChatModel):
        """Deterministic local chat model that follows a scripted policy."""

        policy: Any
        chunk_size: int = 4
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
            return self.bind(tools=list(tools), **kwargs)

        def _decide(self, messages: Sequence[Any]) -> tuple[str, list[dict[str, Any]]]:
            self.calls += 1
            content, calls = _decide(self.policy, _lc_history(messages))
            return content, [
                {"name": n, "args": dict(a), "id": f"lc_{self.calls}_{i}", "type": "tool_call"}
                for i, (n, a) in enumerate(calls)
            ]

        def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None,
                      **kwargs: Any) -> ChatResult:
            content, calls = self._decide(messages)
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content=content, tool_calls=calls))])

        async def _agenerate(self, messages: list[Any], stop: Any = None,
                             run_manager: Any = None, **kwargs: Any) -> ChatResult:
            return self._generate(messages, stop, None, **kwargs)

        def _stream(self, messages: list[Any], stop: Any = None, run_manager: Any = None,
                    **kwargs: Any) -> Any:
            content, calls = self._decide(messages)
            size = self.chunk_size
            for i in range(0, len(content), size):
                yield ChatGenerationChunk(message=AIMessageChunk(content=content[i:i + size]))
            if calls:
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"],
                     "index": i} for i, c in enumerate(calls)]))

        async def _astream(self, messages: list[Any], stop: Any = None,
                           run_manager: Any = None, **kwargs: Any) -> Any:
            for chunk in self._stream(messages, stop, None, **kwargs):
                yield chunk

    return ScriptedChatModel(policy=policy, chunk_size=chunk_size)


async def _run_langgraph(
    rt: Session | None, wl: Workload, knobs: Knobs, stats: dict[str, int]
) -> Any:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.tools import StructuredTool
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    prompt = system_prompt(knobs)
    tools: dict[str, Any] = {}
    for t in wl.tools:
        lc = StructuredTool.from_function(coroutine=t.fn, name=t.name, description=t.description)
        if rt is not None:
            from merkletape.adapters.langgraph import wrap_tool

            lc = wrap_tool(rt, lc, effect=t.effect, state_probe=t.probe,
                           compensator=t.compensator)
        tools[t.name] = lc

    async def call(name: str, args: dict[str, Any]) -> Any:
        return await tools[name].ainvoke(args)

    glue = [StructuredTool.from_function(coroutine=g.build(call), name=g.name,
                                         description=g.description) for g in wl.glue]
    visible = [tools[t.name] for t in wl.tools if t.visible] + glue
    model: Any = scripted_chat_model(wl.policy, knobs.chunk_size)
    if rt is not None:
        from merkletape.adapters.langgraph import wrap_model

        model = wrap_model(rt, model, label=MODEL, stream=knobs.stream)
    extra = {"parallel_tool_calls": True} if knobs.drift else {}
    bound = model.bind_tools(visible, **extra)

    async def call_model(state: MessagesState) -> dict[str, Any]:
        reply = await bound.ainvoke([SystemMessage(prompt), *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(visible, handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    out = await graph.compile().ainvoke(
        {"messages": [HumanMessage(wl.request)]}, {"recursion_limit": 40}
    )
    return {"answer": out["messages"][-1].content or None}


# == OpenAI Agents SDK ===========================================================================

_TOOL_CTX: contextvars.ContextVar[Any] = contextvars.ContextVar("merkletape_bench_tool_ctx")


def _agents_history(items: Any) -> History:
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    out: History = []
    names: dict[str, str] = {}
    for raw in items:
        item = raw if isinstance(raw, Mapping) else raw.model_dump()
        kind = item.get("type")
        if kind == "function_call":
            names[item["call_id"]] = item["name"]
            call = {"name": item["name"], "args": json.loads(item.get("arguments") or "{}")}
            if out and out[-1].get("role") == "assistant" and out[-1].get("pending"):
                out[-1]["tool_calls"].append(call)
            else:
                out.append({"role": "assistant", "tool_calls": [call], "pending": True})
        elif kind == "function_call_output":
            out.append({"role": "tool", "name": names.get(item["call_id"]),
                        "content": item.get("output")})
        else:
            content = item.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, Mapping))
            out.append({"role": item.get("role", "user"), "content": content})
    return out


def scripted_agents_model(policy: Callable[[History], Decision]) -> Any:
    from agents import ModelResponse, Usage
    from agents.models.interface import Model
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    class ScriptedAgentsModel(Model):
        """Deterministic local model for the Agents SDK that follows a scripted policy."""

        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, system_instructions: Any, input: Any, model_settings: Any,
                               tools: Any, output_schema: Any, handoffs: Any, tracing: Any,
                               **kwargs: Any) -> Any:
            self.calls += 1
            content, calls = _decide(policy, _agents_history(input))
            output: list[Any] = []
            if content:
                output.append(ResponseOutputMessage(
                    id=f"fake_msg_{self.calls}", type="message", role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text=content,
                                                annotations=[])]))
            for i, (name, args) in enumerate(calls):
                output.append(ResponseFunctionToolCall(
                    id=f"fake_fc_{self.calls}_{i}", call_id=f"fake_call_{self.calls}_{i}",
                    type="function_call", name=name, arguments=json.dumps(args),
                    status="completed"))
            return ModelResponse(output=output, usage=Usage(requests=1), response_id=None)

        async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError
            yield  # pragma: no cover

    return ScriptedAgentsModel()


async def _run_openai_agents(
    rt: Session | None, wl: Workload, knobs: Knobs, stats: dict[str, int]
) -> Any:
    from agents import (
        Agent,
        FunctionTool,
        ModelSettings,
        RunConfig,
        Runner,
        function_tool,
        set_tracing_disabled,
    )
    from agents.models.interface import Model, ModelProvider

    set_tracing_disabled(True)
    prompt = system_prompt(knobs)
    tools: dict[str, Any] = {}
    for t in wl.tools:
        ft = function_tool(t.fn, name_override=t.name, description_override=t.description)
        if rt is not None:
            from merkletape.adapters.openai_agents import wrap_function_tool

            ft = wrap_function_tool(rt, ft, effect=t.effect, state_probe=t.probe,
                                    compensator=t.compensator)
        tools[t.name] = ft

    async def call(name: str, args: dict[str, Any]) -> Any:
        return await tools[name].on_invoke_tool(_TOOL_CTX.get(), json.dumps(args))

    def glue_tool(g: GlueDef) -> Any:
        base = function_tool(g.build(call), name_override=g.name,
                             description_override=g.description)

        async def invoke(ctx: Any, args_json: str) -> Any:
            token = _TOOL_CTX.set(ctx)
            try:
                return await base.on_invoke_tool(ctx, args_json)
            finally:
                _TOOL_CTX.reset(token)

        return FunctionTool(name=base.name, description=base.description,
                            params_json_schema=base.params_json_schema, on_invoke_tool=invoke,
                            strict_json_schema=base.strict_json_schema)

    visible = [tools[t.name] for t in wl.tools if t.visible] + [glue_tool(g) for g in wl.glue]
    inner = scripted_agents_model(wl.policy)

    class _Provider(ModelProvider):
        def get_model(self, model_name: str | None) -> Model:
            return inner

    provider: ModelProvider = _Provider()
    if rt is not None:
        from merkletape.adapters.openai_agents import RecordingModelProvider

        provider = RecordingModelProvider(rt, inner)
    settings = ModelSettings(parallel_tool_calls=True) if knobs.drift else ModelSettings()
    agent = Agent(name=wl.name, instructions=prompt, tools=visible, model=MODEL,
                  model_settings=settings)
    result = await Runner.run(
        agent, wl.request, max_turns=20,
        run_config=RunConfig(model_provider=provider, tracing_disabled=True),
    )
    return {"answer": result.final_output or None}


# == entry point =================================================================================

_RUNNERS: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {
    "mcp": _run_mcp,
    "langgraph": _run_langgraph,
    "openai_agents": _run_openai_agents,
}


def make_agent(
    framework: str, workload: str, knobs: Knobs | None = None, world: Any = None
) -> tuple[Agent, Workload, dict[str, int]]:
    """agent(rt, task_input) for one framework x workload, plus its world and stats."""
    if framework not in _RUNNERS:
        raise ValueError(f"unknown framework {framework!r}; choose from {FRAMEWORKS}")
    k = knobs or Knobs()
    wl = make_workload(workload, k, world)
    stats: dict[str, int] = {"model_calls": 0}
    runner = _RUNNERS[framework]
    policy = wl.policy

    def counted(history: History) -> Decision:
        stats["model_calls"] += 1
        return policy(history)

    wl.policy = counted

    def agent(rt: Session | None, task_input: Any) -> Any:
        out = asyncio.run(runner(rt, wl, k, stats))
        if k.shout and isinstance(out, dict) and isinstance(out.get("answer"), str):
            out = {**out, "answer": out["answer"].upper()}
        return out

    agent.__name__ = f"{workload}_{framework}"
    agent.__qualname__ = agent.__name__
    return agent, wl, stats

