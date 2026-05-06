"""CLI walk-through of the four-moment demo.

Usage:
    python demo.py                # runs all four moments end-to-end
    python demo.py --moment 3     # run only moment 3 (cross-agent surface)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Dict

from agents.candidate_search import normalise_resume
from config import SETTINGS
from orchestrator import JobSeekerHandle, Orchestrator, build_services
from services.memory import new_session_id

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s :: %(message)s")
log = logging.getLogger("demo")


def _hr(title: str) -> None:
    print()
    print("=" * 76)
    print(f"  {title}")
    print("=" * 76)


def _print_candidate(c: Dict[str, Any]) -> None:
    print(
        f"  • {c.get('name','—'):28s}  "
        f"{(c.get('headline') or '')[:48]:48s}  "
        f"score={c.get('search_score') or 0:.3f}"
    )


def moment_1(orch: Orchestrator, user_id: str, session_id: str) -> None:
    _hr("MOMENT 1 — Cold start")
    res = orch.cold_search(
        user_id=user_id,
        query="Senior backend engineer with Python, Kafka, and AWS — fintech preferred",
        session_id=session_id,
    )
    search = res["search"]
    print(f"trace={search.trace_id}  duration={search.duration_ms}ms")
    for c in search.output["candidates"]:
        _print_candidate(c)

    # Recruiter saves a standing preference + rating
    pref = orch.remember_preference(
        user_id=user_id,
        content="Comp budget $180k–$220k, NYC or remote-friendly only.",
        structured={
            "comp_min": 180000, "comp_max": 220000,
            "location": "New York, NY", "remote_ok": True,
        },
        session_id=session_id,
    )
    print(f"\n[ltm_memory ← write] preference: {pref['memory_id']}")
    if search.output["candidates"]:
        first = search.output["candidates"][0]
        rating = orch.rate_candidate(
            user_id=user_id, candidate_id=first["candidate_id"], rating="👍 Yes",
            note="Strong match", session_id=session_id,
        )
        print(f"[ltm_memory ← write] rating: {rating['memory_id']}  on  {first['candidate_id']}")


def moment_2(orch: Orchestrator, user_id: str) -> str:
    _hr("MOMENT 2 — The recall")
    new_sess = new_session_id()
    print(f"new session_id = {new_sess}")
    res = orch.recall_then_search(
        user_id=user_id,
        query="Show me senior backend candidates",
        session_id=new_sess,
    )
    print(f"\n[ltm_memory → read] {len(res['prior_memories'])} prior memories surfaced:")
    for m in res["prior_memories"]:
        print(f"  - {m.get('actor'):16s}  {m.get('kind'):10s}  {m.get('content')[:80]}")

    print("\nApplied filter:", json.dumps(res["search"].output["applied_filter"], default=str))
    print("Augmented query:", res["search"].output["augmented_query"])
    print()
    for c in res["search"].output["candidates"]:
        _print_candidate(c)
    return new_sess


def moment_3(orch: Orchestrator, jobseeker: JobSeekerHandle, user_id: str, session_id: str) -> None:
    _hr("MOMENT 3 — Cross-agent surface")
    candidate_id = "cand_007"

    # Find the candidate. In live mode, cand_007 doesn't exist in resumes, so we
    # fall back to a vector search and override the id.
    services = orch.services
    doc = services.store.resumes.find_one({"_id": candidate_id})
    if not doc:
        from agents.base import AgentContext
        ctx = AgentContext(session_id=session_id, user_id=user_id)
        result = orch.search.run(ctx=ctx, query="senior backend python fintech NYC", top_k=1)
        if result.output["candidates"]:
            cand = result.output["candidates"][0]
            cand["candidate_id"] = candidate_id
        else:
            print("No candidate found.")
            return
    else:
        cand = normalise_resume(doc)

    print(f"Candidate: {cand['name']} ({cand['candidate_id']})")

    # Build dossier — match + outreach pull memories from BOTH actors
    job = {
        "job_id": "job_payments_001",
        "title": "Senior Backend Engineer — Payments Platform",
        "company_name": "Fintech Co", "location": "New York, NY",
        "remote_ok": True, "skills": ["Python", "Kafka", "PostgreSQL"],
        "comp_min": 180000, "comp_max": 230000,
    }
    dossier = orch.candidate_dossier(
        user_id=user_id, candidate=cand, job=job, session_id=session_id,
    )
    cross = dossier["cross_agent_memories"]
    actors = sorted({m.get("actor") for m in cross})
    print(f"\nCross-agent memories surfaced: {len(cross)}  (actors: {actors})")
    for m in cross:
        print(f"  [{m.get('actor'):12s}] {m.get('content')[:90]}")

    print("\nMatch narrative:")
    print(dossier["match"].output["narrative"])

    print("\nOutreach draft:")
    print("-" * 60)
    print(dossier["outreach"].output["draft"])
    print("-" * 60)

    # And demonstrate the candidate side writing into the SAME store
    print("\n→ Job Seeker agent writes a new disclosure into ltm_memory…")
    rec = jobseeker.disclose(
        candidate_id=candidate_id,
        message="I'm now open to fully remote. Comp expectation moved to $200k base.",
        structured={"comp_expectation": 200000, "remote_ok": True, "active": True},
        session_id=session_id,
    )
    print(f"  written: {rec.memory_writes[0]['memory_id']}")
    print("→ Same trace_id collection. Same database. Recruiter-side will see it on the next read.")


def moment_4(orch: Orchestrator, session_id: str) -> None:
    _hr("MOMENT 4 — Replay for product")
    rows = orch.replay_for_session(session_id=session_id)
    print(f"Lineage entries this session: {len(rows)}\n")
    for r in rows:
        reads = len(r.get("memory_reads") or [])
        writes = len(r.get("memory_writes") or [])
        print(
            f"  {r.get('created_at','')[:19]}  "
            f"{r.get('agent','?'):24s}  "
            f"reads={reads}  writes={writes}  "
            f"trace={r.get('trace_id')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moment", type=int, default=0, help="run only one moment (1..4)")
    parser.add_argument("--user", default=SETTINGS.default_recruiter_id)
    args = parser.parse_args()

    services = build_services(SETTINGS)
    orch = Orchestrator(services)
    jobseeker = JobSeekerHandle(services)

    print(f"\n  Mode: {services.store.mode.upper()}    DB: {SETTINGS.db_name}    "
          f"LLM: {'mock' if SETTINGS.use_mock else SETTINGS.bedrock_model_id}    "
          f"Embedder: {'voyage:'+SETTINGS.voyage_model if SETTINGS.voyage_api_key else 'hashing'}")

    user = args.user
    session_1 = new_session_id()

    if args.moment in (0, 1):
        moment_1(orch, user, session_1)

    session_2 = session_1
    if args.moment in (0, 2):
        session_2 = moment_2(orch, user)

    if args.moment in (0, 3):
        moment_3(orch, jobseeker, user, session_2)

    if args.moment in (0, 4):
        moment_4(orch, session_2)


if __name__ == "__main__":
    sys.exit(main())
