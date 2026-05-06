"""Long-term and short-term memory layer.

The whole demo turns on this module. The same `ltm_memory` collection is written
by the recruiter-side agents (actor='talent_scout', 'candidate_search', etc.)
and by the candidate-side agent (actor='job_seeker'). When the recruiter views
a candidate, we query LTM by `subject_id=<candidate_id>` regardless of actor —
that's the cross-agent moment.

LTM document:
    {
      "memory_id": str,
      "user_id": str,           # the recruiter (or candidate) who owns the lens
      "subject_id": str | None, # candidate id when memory is *about* a candidate
      "actor": str,             # which agent wrote this
      "kind": str,              # 'preference' | 'rating' | 'note' | 'filter'
      "content": str,           # human-readable
      "structured": dict,       # parsed fields (comp band, location, etc.)
      "embedding": list[float],
      "session_id": str,
      "created_at": iso8601 string
    }

STM document (per-session conversation):
    { "session_id", "user_id", "turn", "role", "content", "created_at" }
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class MemoryService:
    store: Any
    embedder: Any

    # ---------- LTM writes ----------
    def write_ltm(
        self,
        *,
        user_id: str,
        actor: str,
        kind: str,
        content: str,
        subject_id: Optional[str] = None,
        structured: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        embedding = self.embedder.embed(content) if content else []
        doc = {
            "memory_id": _new_id("mem"),
            "user_id": user_id,
            "subject_id": subject_id,
            "actor": actor,
            "kind": kind,
            "content": content,
            "structured": structured or {},
            "embedding": embedding,
            "session_id": session_id,
            "created_at": _now(),
        }
        self.store.ltm.insert_one(doc)
        return {k: v for k, v in doc.items() if k != "embedding"}

    # ---------- LTM reads ----------
    def recall_for_user(
        self,
        *,
        user_id: str,
        limit: int = 8,
        kinds: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Recent LTM for a recruiter — used at session start to surface past prefs."""
        filters: Dict[str, Any] = {"user_id": user_id}
        if kinds:
            filters["kind"] = {"$in": kinds}
        rows = self.store.ltm.find(filters, sort=[("created_at", -1)], limit=limit)
        return rows

    def recall_about_subject(
        self,
        *,
        subject_id: str,
        limit: int = 12,
        actors: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """All memories *about* a candidate — across actors. The cross-agent moment.

        Returns recruiter-side and candidate-side notes side by side. The orchestrator
        layers these into the candidate card.
        """
        filters: Dict[str, Any] = {"subject_id": subject_id}
        if actors:
            filters["actor"] = {"$in": actors}
        return self.store.ltm.find(filters, sort=[("created_at", -1)], limit=limit)

    def semantic_recall(
        self,
        *,
        query: str,
        user_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Vector recall — fuzzy match memories to a free-text query."""
        if not query:
            return []
        qvec = self.embedder.embed(query)
        filters: Dict[str, Any] = {}
        if user_id:
            filters["user_id"] = user_id
        if subject_id:
            filters["subject_id"] = subject_id
        try:
            return self.store.ltm.vector_search(
                query_vector=qvec, top_k=top_k, filters=filters or None
            )
        except Exception as exc:
            # If the index isn't ready or we're in mock with no embeddings, fall back.
            logger.debug("LTM vector_search unavailable (%s) — falling back to find().", exc)
            rows = self.store.ltm.find(filters or None, sort=[("created_at", -1)], limit=top_k)
            return rows

    # ---------- STM ----------
    def write_stm(self, *, session_id: str, user_id: str, role: str, content: str) -> Dict[str, Any]:
        existing = self.store.stm.find({"session_id": session_id})
        turn = len(existing) + 1
        doc = {
            "session_id": session_id,
            "user_id": user_id,
            "turn": turn,
            "role": role,
            "content": content,
            "created_at": _now(),
        }
        self.store.stm.insert_one(doc)
        return doc

    def stm_history(self, *, session_id: str, last_n: int = 12) -> List[Dict[str, Any]]:
        rows = self.store.stm.find({"session_id": session_id}, sort=[("turn", 1)])
        return rows[-last_n:]

    def reset_session(self, *, session_id: str) -> int:
        return self.store.stm.delete_many({"session_id": session_id})


def new_session_id() -> str:
    return _new_id("sess")
