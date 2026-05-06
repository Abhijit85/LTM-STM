# LTM-STM — MongoDB on AWS Multi-Agent Knowledge Demo

A 4-minute multi-agent demo showing why one shared memory layer (MongoDB Atlas) beats a fanned-out vector / memory / proxy stack. Recruiter-side personas (Talent Scout = Orchestrator + 3 sub-agents) plus a candidate-side **Job Seeker** agent share a single Atlas-backed memory layer. The same candidate document is read by both sides — that's the wow.

## Architecture

```
                        ┌─────────────────────────────┐
   Recruiter UI ──────► │  Orchestrator (Talent Scout)│
                        └──────────────┬──────────────┘
                                       │ routes
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
   ┌──────────────────┐   ┌──────────────────────┐   ┌────────────────────┐
   │ Candidate Search │   │ Match Recommendation │   │ Outreach Drafting  │
   └────────┬─────────┘   └──────────┬───────────┘   └─────────┬──────────┘
            │                        │                         │
            └────────────────────────┴─────────────────────────┘
                                     │
                                     ▼
                  ┌─────────────────────────────────────────┐
                  │       MongoDB Atlas (single store)      │
                  │  candidates  │ jobs │ ltm_memory │      │
                  │  stm_session │ lineage_log              │
                  │   ▲ Voyage embeddings  ▲ Bedrock KB     │
                  └─────────────────────────────────────────┘
                                     ▲
              ┌──────────────────────┘
              │
   ┌──────────┴───────────┐
   │ Job Seeker (candidate│  ◄── writes the *same* memory the recruiter side reads
   │ side agent)          │
   └──────────────────────┘
```

Single Atlas. Single index. Vector + filter + recall + lineage in one place. No VESPA proxy, no homegrown fan-out.

## The Four Moments (slide 4)

The Streamlit UI has one tab per moment. Run `streamlit run streamlit_app.py` and click through.

### 1. Cold start
New recruiter session. No memory. Standard retrieval + ranking. Recruiter rates candidates and sets preferences (comp band, location flex). The agents write to `ltm_memory`.

### 2. The recall
Next session, same recruiter. Before any retrieval, the orchestrator reads `ltm_memory` keyed by `user_id` and surfaces last session's preferences inline. The actual memory documents are shown in an expander — not a black box.

### 3. Cross-agent surface (the wow)
The same candidate has been chatting with the **Job Seeker** agent (separate persona, same Atlas). They told it: comp expectation, location flex, recent activity. When the recruiter opens that candidate's card, the Talent Scout reads memory by `subject_id` regardless of `actor`, and surfaces what the candidate disclosed elsewhere. **One store. No sync. No proxy.**

### 4. Replay for product
Switch hat to PM. Open the lineage tab. Every agent invocation, every memory read/write, every tool call is in `lineage_log`. Click any output — see the chain that produced it. This is the new compliance angle: traceability for product improvement, not SOX.

## Repo layout

```
LTM-STM/
├── README.md
├── requirements.txt
├── .env.example
├── config.py                  # env + defaults
├── orchestrator.py            # routes user msg → sub-agents, fuses, writes lineage
├── agents/
│   ├── base.py                # BaseAgent: memory injection + lineage hook
│   ├── candidate_search.py    # vector search over candidates
│   ├── match_recommendation.py# scores fit, ranks
│   ├── outreach_drafting.py   # personalized message via Bedrock
│   └── job_seeker.py          # candidate-side agent (cross-agent demo)
├── services/
│   ├── atlas_store.py         # MongoClient + collections + vector index bootstrap
│   ├── embedder.py            # Voyage AI + Hashing fallback
│   ├── llm_client.py          # Bedrock + mock fallback
│   ├── memory.py              # LTM/STM read/write — the heart of the demo
│   └── lineage.py             # append-only audit log
├── scripts/
│   ├── seed_data.py           # candidates + jobs → Atlas with embeddings
│   └── seed_memory.py         # pre-load Job Seeker memory for cross-agent moment
├── data/
│   ├── candidates.json        # 12 sample candidates
│   ├── jobs.json              # 5 sample jobs
│   └── seed_memory.json       # cross-agent memory payload
├── streamlit_app.py           # 4-moment UI
└── demo.py                    # CLI walk-through
```

## Setup

```bash
git clone <this-repo>
cd LTM-STM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env — see below
```

### Mock mode (no AWS / no Atlas)

The repo boots out-of-the-box without credentials. Set `USE_MOCK=true` in `.env` (it's the default in `.env.example`). All Atlas reads/writes go to an in-memory store; Bedrock calls are stubbed with deterministic templates. Good for laptop demos and code review.

### Live mode (Atlas + Bedrock)

Set in `.env`:

```
USE_MOCK=false
MONGODB_ATLAS_URI=mongodb+srv://...
ATLAS_DB_NAME=ltm_stm
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=anthropic.claude-sonnet-4-5-v1:0
VOYAGE_API_KEY=...           # optional — falls back to deterministic hashing embeddings
```

Then bootstrap the data:

```bash
python scripts/seed_data.py        # candidates + jobs + Atlas vector index
python scripts/seed_memory.py      # cross-agent memory for moment #3
```

## Running

```bash
streamlit run streamlit_app.py     # the four-tab demo
python demo.py                     # CLI version of the same flow
```

## What this demo proves

1. **One memory store** — recruiter agent and candidate agent write to the same `ltm_memory` collection. The cross-agent moment is just a different `actor` filter on the same query.
2. **Vector + filter + recall + lineage co-located** — Atlas vector search on `embedding`, structured filters on `actor` / `subject_id` / `kind`, recall ordering by `created_at`, and an append-only `lineage_log` — all in one cluster, one driver, one transaction boundary.
3. **Replay-able** — every output traces back to the memory documents that produced it. This is what product compliance asked for.

The contrast with VESPA + homegrown proxy: in that stack, the cross-agent moment is impossible without a sync layer that you have to build, monitor, and reconcile. Here it's a `find()`.
