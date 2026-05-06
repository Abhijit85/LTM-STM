"""LTM-STM demo UI — one tab per moment from the slide-4 narrative.

    1. Cold start                   — recruiter searches/refines/rates. No memory.
    2. The recall                   — next session, prior preferences surface.
    3. Cross-agent surface          — same candidate, both agents share memory.
    4. Replay for product           — PM-mode lineage trail.

Run:    streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import streamlit as st

from agents.candidate_search import normalise_resume
from config import SETTINGS
from orchestrator import JobSeekerHandle, Orchestrator, build_services

st.set_page_config(
    page_title="LTM-STM • MongoDB on AWS",
    page_icon="🧠",
    layout="wide",
)

# ---------- service bootstrap -------------------------------------------
@st.cache_resource(show_spinner="Connecting to MongoDB Atlas + Bedrock…")
def _services():
    services = build_services(SETTINGS)
    return services


@st.cache_resource(show_spinner=False)
def _orchestrator():
    return Orchestrator(_services())


@st.cache_resource(show_spinner=False)
def _job_seeker():
    return JobSeekerHandle(_services())


services = _services()
orchestrator = _orchestrator()
job_seeker = _job_seeker()

# ---------- session state ------------------------------------------------
if "session_id" not in st.session_state:
    from services.memory import new_session_id
    st.session_state.session_id = new_session_id()
if "user_id" not in st.session_state:
    st.session_state.user_id = SETTINGS.default_recruiter_id
if "last_search" not in st.session_state:
    st.session_state.last_search = None
if "selected_candidate" not in st.session_state:
    st.session_state.selected_candidate = None

# ---------- sidebar ------------------------------------------------------
with st.sidebar:
    st.markdown("### 🟢 LTM-STM Demo")
    st.caption("MongoDB Atlas + Voyage + Bedrock — one shared memory layer.")
    st.write("**Mode:**", "🟢 Atlas (live)" if services.store.mode == "atlas" else "🟡 Mock (in-memory)")
    st.write("**Cluster:**", SETTINGS.mongo_uri.split("@")[-1].split("/")[0] if "@" in SETTINGS.mongo_uri else "—")
    st.write("**DB:**", SETTINGS.db_name)
    st.write("**Embedder:**", "Voyage " + SETTINGS.voyage_model if SETTINGS.voyage_api_key else "Hashing (fallback)")
    st.write("**LLM:**", "Bedrock " + SETTINGS.bedrock_model_id if not SETTINGS.use_mock else "Mock LLM")
    st.write("---")
    st.write("**Recruiter:**", st.session_state.user_id)
    st.write("**Session:**", st.session_state.session_id)
    if st.button("🔄 New session"):
        from services.memory import new_session_id
        st.session_state.session_id = new_session_id()
        st.session_state.last_search = None
        st.session_state.selected_candidate = None
        st.rerun()
    st.write("---")
    st.markdown(
        "**Architecture**\n"
        "Orchestrator (Talent Scout) → 3 sub-agents → MongoDB Atlas. "
        "Job Seeker writes the same `ltm_memory` collection."
    )


# ---------- helpers ------------------------------------------------------
def _candidate_card(c: Dict[str, Any], *, key_prefix: str) -> None:
    cols = st.columns([3, 1])
    with cols[0]:
        st.markdown(f"**{c.get('name','—')}** · _{c.get('headline','')}_")
        st.caption(
            f"{c.get('location') or '—'}  ·  "
            f"{c.get('experience_years') or '—'} yrs  ·  "
            f"score {c.get('search_score') or 0:.3f}"
        )
        if c.get("skills"):
            st.write("**Skills:**", ", ".join(c["skills"][:8]))
        if c.get("snippet"):
            st.markdown(f"> {c['snippet']}")
    with cols[1]:
        if st.button("👀 Open dossier", key=f"{key_prefix}_open_{c['candidate_id']}"):
            st.session_state.selected_candidate = c
            st.session_state.active_tab = "Cross-agent surface"
            st.rerun()
        rate = st.radio(
            "rate", ["—", "👍 Yes", "🤔 Maybe", "👎 No"],
            key=f"{key_prefix}_rate_{c['candidate_id']}",
            horizontal=True, label_visibility="collapsed",
        )
        if rate != "—":
            orchestrator.rate_candidate(
                user_id=st.session_state.user_id,
                candidate_id=c["candidate_id"],
                rating=rate,
                session_id=st.session_state.session_id,
            )
            st.success("rating saved to LTM", icon="🧠")


def _render_memory_doc(m: Dict[str, Any]) -> None:
    label = f"`{m.get('actor','?')}` · {m.get('kind','?')} · {m.get('created_at','')[:19]}"
    with st.expander(label, expanded=False):
        st.write(m.get("content"))
        if m.get("structured"):
            st.json(m["structured"])
        st.caption(f"memory_id: {m.get('memory_id')}  ·  user_id: {m.get('user_id')}  ·  subject_id: {m.get('subject_id')}")


# ---------- tabs ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣  Cold start",
    "2️⃣  The recall",
    "3️⃣  Cross-agent surface",
    "4️⃣  Replay for product",
])


# ============================== MOMENT 1 =================================
with tab1:
    st.subheader("Cold start — recruiter searches, refines, rates")
    st.caption("Standard agent behaviour. No memory yet. Recruiter feedback writes to LTM.")
    q = st.text_input(
        "Recruiter query",
        value="Senior backend engineer with Python and Kafka experience",
        key="cold_q",
    )
    loc = st.text_input("Optional location filter (Atlas index supports `location`)", key="cold_loc")
    if st.button("Search", key="cold_btn", type="primary"):
        with st.spinner("Embedding query and running $vectorSearch on resumes…"):
            res = orchestrator.cold_search(
                user_id=st.session_state.user_id,
                query=q,
                session_id=st.session_state.session_id,
                top_k=SETTINGS.top_k_candidates,
            )
        st.session_state.last_search = res

    if st.session_state.last_search:
        search = st.session_state.last_search["search"]
        st.success(
            f"{len(search.output['candidates'])} candidates · "
            f"trace `{search.trace_id}` · {search.duration_ms} ms"
        )
        for c in search.output["candidates"]:
            _candidate_card(c, key_prefix="cold")

    st.markdown("---")
    st.markdown("### Save a standing preference")
    st.caption("These get persisted to `ltm_memory` and surface in moment 2.")
    pref = st.text_input(
        "Preference (e.g. comp band, location flex)",
        value="Comp budget $180k–$220k, NYC or remote-friendly only.",
        key="cold_pref",
    )
    cols = st.columns(4)
    with cols[0]:
        comp_min = st.number_input("comp_min", value=180000, step=5000, key="cold_min")
    with cols[1]:
        comp_max = st.number_input("comp_max", value=220000, step=5000, key="cold_max")
    with cols[2]:
        location = st.text_input("location", value="New York, NY", key="cold_locp")
    with cols[3]:
        remote_ok = st.checkbox("remote_ok", value=True, key="cold_remote")
    if st.button("💾 Save to LTM", key="cold_save"):
        doc = orchestrator.remember_preference(
            user_id=st.session_state.user_id,
            content=pref,
            structured={
                "comp_min": comp_min, "comp_max": comp_max,
                "location": location, "remote_ok": remote_ok,
            },
            session_id=st.session_state.session_id,
        )
        st.success("Preference saved.")
        st.json({k: v for k, v in doc.items() if k != "embedding"})


# ============================== MOMENT 2 =================================
with tab2:
    st.subheader("The recall — next session, agent surfaces last session's preferences")
    st.caption(
        "Same `user_id`, fresh `session_id`. The orchestrator reads `ltm_memory` keyed by user_id "
        "before the search runs and lifts standing filters into the query."
    )

    if st.button("🌅 Start a new session and search", type="primary"):
        from services.memory import new_session_id
        st.session_state.session_id = new_session_id()
        with st.spinner("Recalling…"):
            res = orchestrator.recall_then_search(
                user_id=st.session_state.user_id,
                query="Show me senior backend candidates",
                session_id=st.session_state.session_id,
            )
        st.session_state.recall_result = res

    res = st.session_state.get("recall_result")
    if res:
        prior = res["prior_memories"]
        search = res["search"]
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown(f"#### 🧠 Recalled from `ltm_memory` ({len(prior)})")
            if not prior:
                st.info("No prior memory yet. Save a preference in moment 1 first, then come back.")
            for m in prior:
                _render_memory_doc(m)
        with col_b:
            st.markdown(f"#### 🔎 Search result ({len(search.output['candidates'])})")
            st.json(
                {"applied_filter": search.output["applied_filter"],
                 "augmented_query": search.output["augmented_query"]}
            )
            for c in search.output["candidates"]:
                _candidate_card(c, key_prefix="recall")


# ============================== MOMENT 3 =================================
with tab3:
    st.subheader("Cross-agent surface — same candidate, both agents share memory")
    st.caption(
        "The Job Seeker agent (candidate-side) writes into the SAME `ltm_memory` collection. "
        "When the recruiter opens a candidate, we query by `subject_id` regardless of `actor`. "
        "One store. No proxy. No sync layer."
    )

    # ---- choose / fetch a candidate ------------------------------------
    selected = st.session_state.get("selected_candidate")
    if selected is None:
        st.info("Pick one of the demo candidates below (these have pre-seeded Job Seeker memory).")
        cols = st.columns(2)
        for i, cand_id in enumerate(["cand_007", "cand_055"]):
            with cols[i]:
                if st.button(f"Open {cand_id}", key=f"pick_{cand_id}"):
                    doc = services.store.resumes.find_one({"_id": cand_id}) or services.store.resumes.find_one({"name": cand_id})
                    if not doc:
                        # In live atlas mode, the demo cand_007 ids won't exist — fallback to any senior backend.
                        from agents.candidate_search import CandidateSearchAgent
                        from agents.base import AgentContext
                        ctx = AgentContext(session_id=st.session_state.session_id, user_id=st.session_state.user_id)
                        result = CandidateSearchAgent(services=services).run(
                            ctx=ctx, query="senior backend python fintech", top_k=1,
                        )
                        if result.output["candidates"]:
                            picked = result.output["candidates"][0]
                            picked["candidate_id"] = cand_id  # rewrite id to match seed memory
                            st.session_state.selected_candidate = picked
                    else:
                        st.session_state.selected_candidate = normalise_resume(doc)
                    st.rerun()
        st.stop()

    st.markdown(f"### Dossier — **{selected.get('name')}**")
    st.write(selected.get("headline"), "·", selected.get("location") or "—")
    if selected.get("snippet"):
        st.markdown(f"> {selected['snippet']}")

    # ---- run match + outreach (reads cross-agent memory) ---------------
    job_choice = st.selectbox(
        "Pair with job",
        options=["job_payments_001", "job_ml_002", "job_data_003"],
    )
    job_doc = services.store.jobs.find_one({"job_id": job_choice}) or {
        "job_id": job_choice, "title": "Senior Backend Engineer — Payments",
        "company_name": "Fintech Co", "location": "New York, NY",
        "remote_ok": True, "skills": ["Python", "Kafka"],
        "comp_min": 180000, "comp_max": 230000,
    }

    if st.button("🔗 Build dossier", type="primary"):
        with st.spinner("Reading cross-agent memory + drafting outreach…"):
            dossier = orchestrator.candidate_dossier(
                user_id=st.session_state.user_id,
                candidate=selected,
                job=job_doc,
                session_id=st.session_state.session_id,
            )
        st.session_state.dossier = dossier

    dossier = st.session_state.get("dossier")
    if dossier:
        cross = dossier["cross_agent_memories"]
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown(f"#### 🔁 Cross-agent memories ({len(cross)})")
            if not cross:
                st.warning(
                    "No memories surfaced for this `subject_id`. Run "
                    "`python scripts/seed_memory.py` first, or scroll down to write one as the candidate."
                )
            actors = {m.get("actor") for m in cross}
            if actors:
                st.write("Actors who contributed:", ", ".join(sorted(actors)))
            for m in cross:
                _render_memory_doc(m)

        with col_b:
            st.markdown("#### 🎯 Match")
            ranked = dossier["match"].output["ranked"]
            for c in ranked:
                st.write(
                    f"- **{c['name']}** — fit `{c['fit_score']:.2f}`  ·  {c['reason']}"
                )
                with st.expander("Why this score", expanded=False):
                    for r in c["reasons"]:
                        st.write("•", r)
            st.markdown(dossier["match"].output["narrative"])

            st.markdown("#### ✉️ Outreach draft")
            st.code(dossier["outreach"].output["draft"], language="markdown")
            st.caption("Hooks used: " + ", ".join(dossier["outreach"].output["hooks_used"]))

    # ---- write as the candidate (Job Seeker side) ----------------------
    st.markdown("---")
    st.markdown("### Switch hat → Job Seeker agent (write the *other* side of memory)")
    msg = st.text_input(
        "Candidate message",
        value="I'm now open to fully remote. Comp expectation moved to $200k base.",
        key="js_msg",
    )
    cols = st.columns(4)
    with cols[0]:
        comp_exp = st.number_input("comp_expectation", value=200000, step=5000, key="js_comp")
    with cols[1]:
        remote_ok_js = st.checkbox("remote_ok", value=True, key="js_remote")
    with cols[2]:
        active = st.checkbox("active", value=True, key="js_active")
    with cols[3]:
        interests = st.text_input("interests", value="payments, ledger", key="js_int")
    if st.button("💬 Write as Job Seeker"):
        rec = job_seeker.disclose(
            candidate_id=selected["candidate_id"],
            message=msg,
            structured={
                "comp_expectation": comp_exp,
                "remote_ok": remote_ok_js,
                "active": active,
                "interests": interests,
            },
            session_id=st.session_state.session_id,
        )
        st.success("Written to the SAME ltm_memory collection.")
        st.json({k: v for k, v in rec.memory_writes[0].items() if k != "embedding"})
        st.info("Click 'Build dossier' again — the recruiter side will surface this without any sync step.")


# ============================== MOMENT 4 =================================
with tab4:
    st.subheader("Replay for product — switch hat to PM")
    st.caption(
        "Every agent call writes a `lineage_log` document — input, memory reads, "
        "memory writes, tool calls, output. Click any row to see the chain."
    )

    scope = st.radio(
        "Scope",
        ["Current session", "All sessions for this recruiter"],
        horizontal=True,
    )
    if scope == "Current session":
        rows = orchestrator.replay_for_session(session_id=st.session_state.session_id)
    else:
        rows = orchestrator.replay_for_user(user_id=st.session_state.user_id)

    if not rows:
        st.info("No lineage yet — run something in moments 1–3 first.")
    for r in rows:
        title = (
            f"{r.get('created_at','')[:19]}  ·  **{r.get('agent','?')}**  "
            f"·  trace `{r.get('trace_id','?')}`"
        )
        with st.expander(title, expanded=False):
            cols = st.columns(2)
            with cols[0]:
                st.markdown("**Input**")
                st.code(r.get("input") or "")
                st.markdown("**Tool calls**")
                st.json(r.get("tool_calls") or [])
                st.caption(f"duration: {r.get('duration_ms')} ms · session: {r.get('session_id')}")
            with cols[1]:
                st.markdown("**Output**")
                st.json(r.get("output"))
                st.markdown(f"**Memory reads ({len(r.get('memory_reads') or [])})**")
                for m in r.get("memory_reads") or []:
                    _render_memory_doc(m)
                st.markdown(f"**Memory writes ({len(r.get('memory_writes') or [])})**")
                for m in r.get("memory_writes") or []:
                    _render_memory_doc(m)
