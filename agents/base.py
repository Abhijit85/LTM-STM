"""Common base for sub-agents. Holds shared services + a lineage helper."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class AgentContext:
    """Per-invocation context that flows through the orchestrator → sub-agents."""

    session_id: str
    user_id: str
    parent_trace_id: Optional[str] = None


@dataclass
class AgentResult:
    """Uniform return shape so the orchestrator can fuse outputs."""

    agent: str
    output: Any
    memory_reads: List[Dict[str, Any]]
    memory_writes: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    duration_ms: int
    trace_id: Optional[str] = None
    summary: str = ""


class BaseAgent:
    """All sub-agents inherit this. They share store / embedder / llm / memory / lineage."""

    name: str = "base"

    def __init__(self, *, services) -> None:
        self.services = services
        self.store = services.store
        self.embedder = services.embedder
        self.llm = services.llm
        self.memory = services.memory
        self.lineage = services.lineage
        self.settings = services.settings

    def _record(self, *, ctx: AgentContext, result: AgentResult) -> AgentResult:
        rec = self.lineage.record(
            session_id=ctx.session_id,
            user_id=ctx.user_id,
            agent=self.name,
            input_summary=result.summary,
            output_summary=_compact_output(result.output),
            memory_reads=result.memory_reads,
            memory_writes=result.memory_writes,
            tool_calls=result.tool_calls,
            duration_ms=result.duration_ms,
            parent_trace_id=ctx.parent_trace_id,
        )
        result.trace_id = rec["trace_id"]
        return result

    def _timed(self, fn, *args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        return out, int((time.time() - t0) * 1000)


def _compact_output(out: Any) -> Any:
    """Trim large fields for lineage display."""
    if isinstance(out, dict):
        compact = {}
        for k, v in out.items():
            if isinstance(v, str) and len(v) > 400:
                compact[k] = v[:400] + "…"
            elif isinstance(v, list) and len(v) > 8:
                compact[k] = v[:8] + [f"+{len(v) - 8} more"]
            else:
                compact[k] = v
        return compact
    if isinstance(out, list):
        return [_compact_output(x) for x in out[:8]]
    return out
