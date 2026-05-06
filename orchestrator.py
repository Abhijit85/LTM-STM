"""Orchestrator (Talent Scout).

Holds the four sub-agents and a `Services` bundle that they all share. Public methods
mirror the four moments from slide 4:

    - cold_search()        → moment 1
    - recall_then_search() → moment 2
    - candidate_dossier()  → moment 3 (cross-agent surface)
    - replay_for_session() → moment 4 (PM lineage view)

A separate `JobSeekerHandle` wraps the candidate-side agent so the demo UI can
write into the *same* memory layer from the candidate's side.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agents.base import AgentContext
from agents.candidate_search import CandidateSearchAgent
from agents.job_seeker import JobSeekerAgent
from agents.match_recommendation import MatchRecommendationAgent
from agents.outreach_drafting import OutreachDraftingAgent
from config import SETTINGS, Settings
from services.atlas_store import Store
from services.embedder import build_embedder
from services.lineage import LineageRecorder
from services.llm_client import build_llm_client
from services.memory import MemoryService, new_session_id


@dataclass
class Services:
    """Bundle passed into every agent."""

    settings: Settings
    store: Store
    embedder: Any
    llm: Any
    memory: MemoryService
    lineage: LineageRecorder


def build_services(settings: Settings = SETTINGS) -> Services:
    store = Store(settings=settings)
    embedder = build_embedder(
        voyage_api_key=settings.voyage_api_key,
        voyage_model=settings.voyage_model,
        dim=settings.embedding_dim,
    )
    llm = build_llm_client(settings=settings)
    memory = MemoryService(store=store, embedder=embedder)
    lineage = LineageRecorder(store=store)

    # Mock mode: auto-load fixtures so the demo Just Runs.
    if store.mode == "mock" and store.resumes.count() == 0:
        from scripts.seed_data import seed_mock, seed_mock_memory

        seed_mock(store, embedder)
        seed_mock_memory(store, embedder)
    # Hybrid mode (live resumes, in-memory memory): seed only the cross-agent
    # memory documents — the resumes collection is live and we don't touch it.
    elif store.mode == "atlas" and settings.memory_backend == "mock" and store.ltm.count() == 0:
        from scripts.seed_data import seed_mock_memory

        seed_mock_memory(store, embedder)

    return Services(
        settings=settings, store=store, embedder=embedder,
        llm=llm, memory=memory, lineage=lineage,
    )


class Orchestrator:
    """Talent Scout orchestrator. Owns the 3 recruiter-side sub-agents."""

    def __init__(self, services: Services) -> None:
        self.services = services
        self.search = CandidateSearchAgent(services=services)
        self.match = MatchRecommendationAgent(services=services)
        self.outreach = OutreachDraftingAgent(services=services)

    # ---------- moment 1: cold start --------------------------------------
    def cold_search(
        self, *, user_id: str, query: str, session_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        ctx = AgentContext(session_id=session_id or new_session_id(), user_id=user_id)
        self.services.memory.write_stm(
            session_id=ctx.session_id, user_id=user_id, role="user", content=query,
        )
        search = self.search.run(ctx=ctx, query=query, top_k=top_k)
        return {"session_id": ctx.session_id, "search": search}

    # ---------- moment 2: recall + search ---------------------------------
    def recall_then_search(
        self, *, user_id: str, query: str, session_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        ctx = AgentContext(session_id=session_id or new_session_id(), user_id=user_id)
        prior = self.services.memory.recall_for_user(
            user_id=user_id, limit=self.services.settings.memory_recall_limit,
        )
        self.services.memory.write_stm(
            session_id=ctx.session_id, user_id=user_id, role="user", content=query,
        )
        search = self.search.run(ctx=ctx, query=query, top_k=top_k)
        return {"session_id": ctx.session_id, "prior_memories": prior, "search": search}

    # ---------- save recruiter feedback ----------------------------------
    def remember_preference(
        self, *, user_id: str, content: str, structured: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.services.memory.write_ltm(
            user_id=user_id, actor="talent_scout", kind="preference",
            content=content, structured=structured or {}, session_id=session_id,
        )

    def rate_candidate(
        self, *, user_id: str, candidate_id: str, rating: str, note: str = "",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        content = f"{rating} on {candidate_id}: {note}" if note else f"{rating} on {candidate_id}"
        return self.services.memory.write_ltm(
            user_id=user_id, actor="talent_scout", kind="rating", content=content,
            subject_id=candidate_id, structured={"rating": rating, "note": note},
            session_id=session_id,
        )

    # ---------- moment 3: cross-agent dossier -----------------------------
    def candidate_dossier(
        self, *, user_id: str, candidate: Dict[str, Any],
        job: Optional[Dict[str, Any]] = None, session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ctx = AgentContext(session_id=session_id or new_session_id(), user_id=user_id)
        match = self.match.run(ctx=ctx, candidates=[candidate], job=job)
        outreach = self.outreach.run(ctx=ctx, candidate=candidate, job=job)
        return {
            "session_id": ctx.session_id,
            "match": match,
            "outreach": outreach,
            # The cross-agent reads are already in match.memory_reads, but lift them
            # explicitly for the UI's "cross-agent surface" panel.
            "cross_agent_memories": match.memory_reads,
        }

    # ---------- moment 4: replay -----------------------------------------
    def replay_for_session(self, *, session_id: str) -> List[Dict[str, Any]]:
        return self.services.lineage.trail_for_session(session_id=session_id)

    def replay_for_user(self, *, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return self.services.lineage.trail_for_user(user_id=user_id, limit=limit)


class JobSeekerHandle:
    """Thin wrapper to drive the candidate-side agent from the demo UI."""

    def __init__(self, services: Services) -> None:
        self.agent = JobSeekerAgent(services=services)

    def disclose(
        self, *, candidate_id: str, message: str,
        structured: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ):
        ctx = AgentContext(session_id=session_id or new_session_id(), user_id=candidate_id)
        return self.agent.disclose(
            ctx=ctx, candidate_id=candidate_id, message=message, structured=structured,
        )
