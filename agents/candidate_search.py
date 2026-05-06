"""Candidate Search sub-agent.

Embeds the recruiter's free-text query with Voyage (or hashing fallback) and runs
$vectorSearch against `resumes`. Reads recruiter LTM first to lift any standing
filters (e.g. location, must-have skills, comp band) into the query.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import AgentContext, AgentResult, BaseAgent


class CandidateSearchAgent(BaseAgent):
    name = "candidate_search"

    def run(
        self,
        *,
        ctx: AgentContext,
        query: str,
        top_k: Optional[int] = None,
        location_filter: Optional[str] = None,
    ) -> AgentResult:
        top_k = top_k or self.settings.top_k_candidates

        # 1. Pull standing recruiter preferences from LTM ----------------------
        prefs = self.memory.recall_for_user(
            user_id=ctx.user_id,
            limit=self.settings.memory_recall_limit,
            kinds=["preference", "filter"],
        )

        # Lift any structured filters from the most recent preference doc.
        merged_filter = self._derive_filter(prefs, location_filter)

        # 2. Embed the augmented query ---------------------------------------
        query_text = self._augment_query(query, prefs)
        (qvec, _embed_ms) = self._timed(self.embedder.embed, query_text)

        tool_calls: List[Dict[str, Any]] = [
            {
                "tool": "embed",
                "model": getattr(self.embedder, "model", "hashing"),
                "input_chars": len(query_text),
            }
        ]

        # 3. Vector search against resumes ------------------------------------
        search_filter = {"location": merged_filter["location"]} if merged_filter.get("location") else None
        try:
            (results, search_ms) = self._timed(
                self.store.resumes.vector_search,
                query_vector=qvec, top_k=top_k, filters=search_filter,
            )
        except Exception:
            # If vector search fails (e.g., index not ready, transient), fall back
            # to a non-filtered version, then a plain find().
            try:
                (results, search_ms) = self._timed(
                    self.store.resumes.vector_search,
                    query_vector=qvec, top_k=top_k, filters=None,
                )
            except Exception:
                (results, search_ms) = self._timed(
                    self.store.resumes.find, sort=[("created_at", -1)], limit=top_k,
                )

        tool_calls.append({
            "tool": "atlas.vector_search",
            "collection": self.store.resumes.name,
            "index": self.store.resumes.index_name,
            "filters": search_filter,
            "duration_ms": search_ms,
            "hits": len(results),
        })

        # 4. Normalise candidate cards ---------------------------------------
        cards = [normalise_resume(r) for r in results]

        summary = (
            f"q='{query[:80]}' top_k={top_k} prefs={len(prefs)} "
            f"hits={len(cards)} filter={search_filter or {}}"
        )
        result = AgentResult(
            agent=self.name,
            output={
                "candidates": cards,
                "applied_filter": merged_filter,
                "augmented_query": query_text,
                "preferences_used": [p.get("content") for p in prefs],
            },
            memory_reads=prefs,
            memory_writes=[],
            tool_calls=tool_calls,
            duration_ms=search_ms,
            summary=summary,
        )
        return self._record(ctx=ctx, result=result)

    @staticmethod
    def _derive_filter(prefs: List[Dict[str, Any]], explicit_location: Optional[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if explicit_location:
            out["location"] = explicit_location
        for p in prefs:
            structured = p.get("structured") or {}
            if "location" in structured and "location" not in out:
                out["location"] = structured["location"]
            if "comp_min" in structured and "comp_min" not in out:
                out["comp_min"] = structured["comp_min"]
            if "comp_max" in structured and "comp_max" not in out:
                out["comp_max"] = structured["comp_max"]
            if "remote_ok" in structured and "remote_ok" not in out:
                out["remote_ok"] = structured["remote_ok"]
            if "must_have_skills" in structured and "must_have_skills" not in out:
                out["must_have_skills"] = structured["must_have_skills"]
        return out

    @staticmethod
    def _augment_query(query: str, prefs: List[Dict[str, Any]]) -> str:
        skills: List[str] = []
        for p in prefs:
            ms = (p.get("structured") or {}).get("must_have_skills") or []
            skills.extend(ms)
        if not skills:
            return query
        # Append must-haves as soft hints — the embedder will pull them into the vector.
        return f"{query}. Required skills: {', '.join(sorted(set(skills)))}."


def normalise_resume(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a resumes-collection document into a uniform candidate card."""
    name = doc.get("name") or doc.get("profile", {}).get("name") or "Candidate"
    title = doc.get("resume_title") or (doc.get("category") or [""])[0]
    text = doc.get("resume_text") or ""
    snippet = (text[:280] + "…") if len(text) > 280 else text
    return {
        "candidate_id": str(doc.get("_id") or doc.get("candidate_id") or doc.get("name") or name),
        "name": name,
        "headline": title,
        "location": doc.get("location"),
        "experience_years": doc.get("experience_years"),
        "skills": (doc.get("skills") or [])[:10],
        "categories": doc.get("category") or [],
        "snippet": snippet,
        "search_score": doc.get("search_score"),
    }
