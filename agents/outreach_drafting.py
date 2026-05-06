"""Outreach Drafting sub-agent.

Generates a personalized first-touch message. Reads cross-agent memory about the
candidate so the draft references things the candidate actually disclosed (without
revealing the source) — e.g., comp band, location flex, recent activity.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .base import AgentContext, AgentResult, BaseAgent


class OutreachDraftingAgent(BaseAgent):
    name = "outreach_drafting"

    def run(
        self,
        *,
        ctx: AgentContext,
        candidate: Dict[str, Any],
        job: Optional[Dict[str, Any]] = None,
        company: str = "MongoDB",
    ) -> AgentResult:
        subject_id = candidate.get("candidate_id")
        cross = (
            self.memory.recall_about_subject(subject_id=subject_id, limit=6)
            if subject_id else []
        )

        hooks = _build_hooks(candidate, cross, job)

        payload = {
            "candidate_name": candidate.get("name"),
            "role": (job or {}).get("title", "the role"),
            "company": company,
            "hooks": hooks,
        }
        prompt = (
            "OUTREACH_DRAFT\n"
            "Write a warm, concise (≤6 lines) first-touch outreach. Do not mention 'memory' "
            "or 'database'. Reference one or two of the hooks naturally.\n"
            f"```json\n{json.dumps(payload, default=str)}\n```\n"
        )
        try:
            draft = self.llm.generate(prompt=prompt)
        except Exception as exc:
            draft = f"[LLM unavailable: {exc}] Hi {candidate.get('name','there')}, ..."

        # Persist the outreach as an LTM 'note' so future runs surface it as context.
        write_doc = self.memory.write_ltm(
            user_id=ctx.user_id,
            actor=self.name,
            kind="outreach",
            content=draft,
            subject_id=subject_id,
            structured={"job_title": (job or {}).get("title"), "company": company},
            session_id=ctx.session_id,
        )

        result = AgentResult(
            agent=self.name,
            output={
                "draft": draft,
                "candidate_id": subject_id,
                "hooks_used": hooks,
            },
            memory_reads=cross,
            memory_writes=[write_doc],
            tool_calls=[{"tool": "llm.generate", "purpose": "OUTREACH_DRAFT"}],
            duration_ms=0,
            summary=f"draft for {candidate.get('name')} re {(job or {}).get('title','role')}",
        )
        return self._record(ctx=ctx, result=result)


def _build_hooks(
    candidate: Dict[str, Any],
    cross: List[Dict[str, Any]],
    job: Optional[Dict[str, Any]],
) -> List[str]:
    hooks: List[str] = []

    if candidate.get("headline"):
        hooks.append(f"your background as {candidate['headline']} stood out")
    if candidate.get("experience_years"):
        hooks.append(f"{candidate['experience_years']} years of relevant experience")
    if candidate.get("skills"):
        top = ", ".join(candidate["skills"][:3])
        hooks.append(f"strong skill stack ({top})")

    for m in cross:
        if m.get("actor") == "job_seeker":
            structured = m.get("structured") or {}
            if structured.get("remote_ok"):
                hooks.append("we can support remote / hybrid arrangements")
            if "comp_expectation" in structured:
                hooks.append("our compensation band lines up with what we've seen for your level")
            if structured.get("interests"):
                hooks.append(
                    f"the role overlaps with your interests in {structured['interests']}"
                )
    return hooks[:4]
