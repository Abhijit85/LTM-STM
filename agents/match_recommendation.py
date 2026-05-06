"""Match Recommendation sub-agent.

Takes a list of candidate cards + a target job and produces a ranked recommendation
with a per-candidate fit explanation. Uses LTM (recruiter preferences + cross-agent
notes about the candidate) to nudge the score.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .base import AgentContext, AgentResult, BaseAgent


class MatchRecommendationAgent(BaseAgent):
    name = "match_recommendation"

    def run(
        self,
        *,
        ctx: AgentContext,
        candidates: List[Dict[str, Any]],
        job: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        # Read cross-agent memory once per candidate (subject_id) to surface what the
        # candidate told the Job Seeker agent. Same store, single call per candidate.
        all_reads: List[Dict[str, Any]] = []
        scored: List[Dict[str, Any]] = []
        for c in candidates:
            cross = self.memory.recall_about_subject(
                subject_id=c.get("candidate_id"), limit=5
            )
            all_reads.extend(cross)
            score, reasons = _score(c, job, cross)
            scored.append(
                {
                    **c,
                    "fit_score": score,
                    "reason": reasons[0] if reasons else "vector similarity",
                    "reasons": reasons,
                    "cross_agent_notes": [
                        {
                            "actor": m.get("actor"),
                            "kind": m.get("kind"),
                            "content": m.get("content"),
                            "created_at": m.get("created_at"),
                        }
                        for m in cross
                    ],
                }
            )
        scored.sort(key=lambda x: x.get("fit_score", 0.0), reverse=True)

        narrative = self._narrative(scored, job)

        result = AgentResult(
            agent=self.name,
            output={"ranked": scored, "narrative": narrative},
            memory_reads=all_reads,
            memory_writes=[],
            tool_calls=[
                {"tool": "score.fit", "candidates": len(candidates)},
                {"tool": "llm.generate", "model": getattr(self.llm, "_config", None).__class__.__name__ if hasattr(self.llm, "_config") else "MockLLM", "purpose": "RECOMMENDATION"},
            ],
            duration_ms=0,
            summary=f"job={(job or {}).get('title','-')} candidates={len(candidates)}",
        )
        return self._record(ctx=ctx, result=result)

    def _narrative(self, ranked: List[Dict[str, Any]], job: Optional[Dict[str, Any]]) -> str:
        prompt = (
            "RECOMMENDATION\n"
            "You are a recruiter assistant. Produce a 4-line ranked summary of the best matches "
            "for the job below.\n"
            f"```json\n{json.dumps({'candidates': ranked[:5], 'job': job or {}}, default=str)}\n```\n"
        )
        try:
            return self.llm.generate(prompt=prompt)
        except Exception as exc:
            return f"[LLM unavailable: {exc}]\n" + "\n".join(
                f"  • {c['name']} (fit={c['fit_score']:.2f}) — {c.get('reason','')}"
                for c in ranked[:5]
            )


# ---------- scoring -------------------------------------------------------
def _score(
    candidate: Dict[str, Any],
    job: Optional[Dict[str, Any]],
    cross_memories: List[Dict[str, Any]],
) -> tuple[float, List[str]]:
    base = float(candidate.get("search_score") or 0.5)
    reasons: List[str] = [f"vector similarity {base:.2f}"]

    job = job or {}
    cand_skills = {s.lower() for s in candidate.get("skills") or []}
    job_skills = {s.lower() for s in job.get("skills") or []}
    overlap = cand_skills & job_skills
    if overlap:
        delta = min(0.2, 0.05 * len(overlap))
        base += delta
        reasons.append(f"skills overlap: {', '.join(sorted(overlap))}")

    if job.get("location") and candidate.get("location"):
        if candidate["location"].split(",")[-1].strip().lower() in job["location"].lower():
            base += 0.05
            reasons.append("location match")

    # Cross-agent boosts: recent activity, comp expectation in band, remote ok, etc.
    for m in cross_memories:
        if m.get("actor") == "job_seeker":
            structured = m.get("structured") or {}
            if structured.get("remote_ok") and job.get("remote_ok"):
                base += 0.04
                reasons.append("candidate confirmed remote OK to Job Seeker agent")
            if structured.get("active") is True:
                base += 0.03
                reasons.append("recent activity (Job Seeker session)")
            if "comp_expectation" in structured and job.get("comp_max"):
                if structured["comp_expectation"] <= job["comp_max"]:
                    base += 0.03
                    reasons.append("comp expectation within band (cross-agent)")

    return min(1.0, base), reasons
