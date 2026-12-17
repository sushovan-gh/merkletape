"""Shared helpers for framework adapters (docs/architecture.md section 1.4).

Adapters are thin: they map framework objects onto the boundary API (Session.llm / allm,
register_tool, invoke_tool / ainvoke_tool). Hashing, guarding and fault injection stay in the
core, so every framework is recorded, replayed, forked and fault-injected the same way.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Mapping
from importlib import metadata
from types import ModuleType
from typing import Any

from merkletape.core.events import Effect

#: Framework versions each adapter was tested against (recorded in environment_fingerprint).
TESTED_VERSIONS: dict[str, dict[str, str]] = {
    "mcp": {"mcp": ">=1.20,<3"},
    "langgraph": {"langgraph": ">=1.0,<2", "langchain-core": ">=1.0,<2"},
    "openai_agents": {"openai-agents": ">=0.4,<1"},
}

#: Distribution names whose installed versions are recorded for each adapter.
ADAPTER_PACKAGES: dict[str, tuple[str, ...]] = {
    "mcp": ("mcp",),
    "langgraph": ("langgraph", "langchain-core"),
    "openai_agents": ("openai-agents", "openai"),
}

_EXTRA = {"mcp": "mcp", "langgraph": "langgraph", "openai_agents": "openai-agents"}


def require(module: str, adapter: str) -> ModuleType:
    """Import an optional framework module or explain which extra installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        extra = _EXTRA.get(adapter, adapter)
        raise ImportError(
            f"merkletape.adapters.{adapter} needs the optional dependency {module!r}; "
            f"install it with: pip install 'merkletape[{extra}]'"
        ) from exc


def installed(names: tuple[str, ...] | list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def adapter_packages(adapter: str) -> dict[str, str]:
    """Installed versions of an adapter's framework (pass as packages= to mt.run)."""
    return installed(ADAPTER_PACKAGES[adapter])


def effect_override(
    name: str, effects: Mapping[str, Effect | str] | None, default: Effect
) -> Effect:
    if effects and name in effects:
        return Effect(effects[name])
    return default


def to_jsonable(value: Any) -> Any:
    """Plain JSON data from pydantic models, dataclasses, tuples and mappings."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True, by_alias=True)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value
