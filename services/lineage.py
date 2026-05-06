"""Append-only lineage / replay log.

Every agent invocation writes a `lineage_log` document recording inputs, the
memory documents read, the memory documents written, tool calls, and the output.
The PM-replay tab reads this back and renders the chain that produced any output.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_trace_id() -> str:
    return f"tr_{uuid.uuid4().hex[:10]}"


@dataclass
class LineageRecorder:
    store: Any

    def record(
        self,
        *,
        session_id: str,
        user_id: str,
        agent: str,
        input_summary: str,
        output_summary: str,
        memory_reads: Optional[List[Dict[str, Any]]] = None,
        memory_writes: Optional[List[Dict[str, Any]]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        duration_ms: Optional[int] = None,
        parent_trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc = {
            "trace_id": _new_trace_id(),
            "parent_trace_id": parent_trace_id,
            "session_id": session_id,
            "user_id": user_id,
            "agent": agent,
            "input": input_summary,
            "output": output_summary,
            "memory_reads": [
                {k: v for k, v in m.items() if k != "embedding"} for m in (memory_reads or [])
            ],
            "memory_writes": [
                {k: v for k, v in m.items() if k != "embedding"} for m in (memory_writes or [])
            ],
            "tool_calls": tool_calls or [],
            "duration_ms": duration_ms,
            "created_at": _now(),
        }
        self.store.lineage.insert_one(doc)
        return doc

    def trail_for_session(self, *, session_id: str) -> List[Dict[str, Any]]:
        return self.store.lineage.find({"session_id": session_id}, sort=[("created_at", 1)])

    def trail_for_user(self, *, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return self.store.lineage.find(
            {"user_id": user_id}, sort=[("created_at", -1)], limit=limit
        )
