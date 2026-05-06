"""Job Seeker — the candidate-side agent.

This is the same architecture as the recruiter side, but with `actor='job_seeker'`.
The whole point of the demo: when the candidate tells *this* agent about comp
expectation, location flex, or recent activity, the memory write goes into the
*same* `ltm_memory` collection. The recruiter-side Match + Outreach agents read
those documents back. One store. No sync.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .base import AgentContext, AgentResult, BaseAgent


class JobSeekerAgent(BaseAgent):
    name = "job_seeker"

    def disclose(
        self,
        *,
        ctx: AgentContext,
        candidate_id: str,
        message: str,
        structured: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        """Candidate volunteers a fact (comp, location, activity). Persisted as LTM."""
        write = self.memory.write_ltm(
            user_id=candidate_id,                 # candidate is the user on this side
            actor=self.name,
            kind="preference",
            content=message,
            subject_id=candidate_id,              # subject = themselves; recruiter side queries by this
            structured=structured or {},
            session_id=ctx.session_id,
        )

        result = AgentResult(
            agent=self.name,
            output={"message": message, "structured": structured or {}},
            memory_reads=[],
            memory_writes=[write],
            tool_calls=[{"tool": "memory.write_ltm", "kind": "preference"}],
            duration_ms=0,
            summary=f"candidate {candidate_id} disclosed: {message[:80]}",
        )
        return self._record(ctx=ctx, result=result)

    def chat(self, *, ctx: AgentContext, candidate_id: str, message: str) -> AgentResult:
        """Conversational turn — STM only, no LTM write."""
        self.memory.write_stm(
            session_id=ctx.session_id, user_id=candidate_id,
            role="user", content=message,
        )
        reply = (
            "Thanks for sharing — noted. I'll surface roles that match those preferences."
        )
        self.memory.write_stm(
            session_id=ctx.session_id, user_id=candidate_id,
            role="assistant", content=reply,
        )
        result = AgentResult(
            agent=self.name,
            output={"reply": reply},
            memory_reads=[],
            memory_writes=[],
            tool_calls=[{"tool": "memory.write_stm"}],
            duration_ms=0,
            summary=f"chat({candidate_id}): {message[:60]}",
        )
        return self._record(ctx=ctx, result=result)
